//! Binary entrypoint for `trace-collector`.

use clap::Parser;
use serde_json::json;

use std::env;
use std::fs;
use std::io::{IsTerminal, Read, Write};
use std::process::ExitCode as StdExitCode;
use std::sync::Arc;
use trace_collector::cli::{
    AssessArgs, Cli, Command, DiscoverArgs, PrepareArgs, SearchArgs, SubmitArgs, TraceInput,
    TriageArgs, WorkspaceCommand,
};
use trace_collector::detector::{Eg2CpuDetector, resolve_model_dir};
use trace_collector::discover::{DiscoverOptions, discover_sessions, format_discovery_table};
use trace_collector::doctor::{format_human_table, run_doctor};
use trace_collector::envelope::{PackageOptions, package_envelope_v1};
use trace_collector::error::{CollectorError, ExitCode};
use trace_collector::explain::{capabilities, format_explain, get_explain};
use trace_collector::harnesses::hermes::{extract_hermes_session_jsonl, is_sqlite_source};
use trace_collector::harnesses::opencode::{extract_opencode_session_jsonl, is_opencode_sqlite_db};
use trace_collector::http_transport::{HttpTransport, ReqwestTransport, read_private_token_file};
use trace_collector::privacy::{Assessment, Policy};
use trace_collector::provenance::AllowRoots;
use trace_collector::redactor::{RedactOptions, RedactedTrace, assess_jsonl};
use trace_collector::review_tui::{ColorMode, ReviewOutputMode, load_review_target, run_review};
use trace_collector::search::{
    SearchOptions, format_search_table, parse_since_now, search_sessions,
};
use trace_collector::submit::{
    HfSubmitTarget, SubmitMode, SubmitRequest, TargetSelection, TcSubmitTarget, execute_submit,
    format_submit_human,
};
use trace_collector::triage::{
    LocalSpanTriageModel, TriagePolicy, format_triage_table, load_spans_from_jsonl, triage_spans,
};
use trace_collector::upload_hf::{HfTarget, HfUploadConfig};
use trace_collector::upload_tc::TcUploadConfig;
use trace_collector::workspace::{
    CaseSensitivity, HoldOrigin, RecordHeldInput, RecordPreparedInput, SessionStatus, Workspace,
    derive_session_id, format_grep_table, format_sessions_table,
};

fn main() -> StdExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code.into_process_code(),
        Err(err) => {
            eprintln!("error: {err}");
            err.exit_code().into_process_code()
        }
    }
}

/// Write `text` to stdout, treating `BrokenPipe` (e.g. `| head`) as clean EOF (exit 0).
fn write_stdout_all(text: &str) -> Result<(), CollectorError> {
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(CollectorError::io("<stdout>", err)),
    }
}

/// Write `text` followed by a newline to stdout, treating `BrokenPipe` as clean EOF (exit 0).
fn write_stdout_line(text: &str) -> Result<(), CollectorError> {
    let mut out = std::io::stdout().lock();
    let res = out
        .write_all(text.as_bytes())
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush());
    match res {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(CollectorError::io("<stdout>", err)),
    }
}

fn should_use_color(no_color_flag: bool) -> ColorMode {
    if no_color_flag
        || !std::io::stdout().is_terminal()
        || std::env::var_os("NO_COLOR").is_some()
        || std::env::var_os("CI").is_some()
        || std::env::var("TERM").ok().as_deref() == Some("dumb")
    {
        ColorMode::Plain
    } else {
        ColorMode::Ansi
    }
}

fn assess_source(
    input: &TraceInput,
    keep_reviewed: Option<&str>,
) -> Result<(AllowRoots, Option<RedactedTrace>, Assessment), CollectorError> {
    let TraceInput {
        source,
        allow_roots,
        session,
        opaque_ciphertext,
        model_dir,
        privacy_policy,
        redact,
        warn,
    } = input;
    let policy = Policy::load(privacy_policy.as_deref(), redact, warn)?;
    let roots = AllowRoots::try_new(allow_roots)?;
    let raw_jsonl = if is_sqlite_source(source) {
        let sid = session.as_deref().unwrap_or("");
        if is_opencode_sqlite_db(source) {
            extract_opencode_session_jsonl(source, sid, &roots)?
        } else {
            extract_hermes_session_jsonl(source, sid, &roots)?
        }
    } else {
        fs::read_to_string(source).map_err(|e| CollectorError::io(source, e))?
    };

    // Enforce `--allow-root` across every explicit workspace path BEFORE
    // resolving/loading heavy neural model weights so out-of-root inputs
    // fail closed immediately with exit 2 and zero side effects.
    trace_collector::redactor::validate_jsonl_allow_roots(&raw_jsonl, source, &roots)?;

    let resolved_model_dir = resolve_model_dir(model_dir.as_deref()).ok_or_else(|| {
        CollectorError::Environment {
            message: "egemma-pii-secrets model weights not found".to_owned(),
            hint: "pass --model-dir <dir> or set TC_MODEL_DIR (run `trace-collector doctor` to inspect)".to_owned(),
        }
    })?;
    let detector = Eg2CpuDetector::load(&resolved_model_dir)?;

    let (trace, report) = assess_jsonl(
        &raw_jsonl,
        source,
        &roots,
        &detector,
        RedactOptions {
            opaque_ciphertext: *opaque_ciphertext,
        },
        &policy,
        keep_reviewed,
    )?;
    Ok((roots, trace, report))
}

fn print_assessment(report: &Assessment, json: bool) -> Result<ExitCode, CollectorError> {
    if json {
        write_stdout_line(&serde_json::to_string_pretty(&report.report(false))?)?;
    } else {
        write_stdout_all(&report.describe())?;
    }
    Ok(if report.pending() || report.ignored_file_hold() {
        ExitCode::SafetyBlock
    } else {
        ExitCode::Success
    })
}

fn print_json_error(err: &CollectorError) -> ExitCode {
    let code = match err {
        CollectorError::SafetyBlock { code, .. } => *code,
        CollectorError::InvalidInput { .. } | CollectorError::Json(_) => "invalid_input_or_policy",
        CollectorError::Io { .. } => "input_unavailable",
        _ => "detector_unavailable",
    };
    println!(
        "{}",
        json!({"schema":"privacy-assessment/v1","status":"error","code":code,"exit_code":err.exit_code().as_u8(),"next_action":"stop","artifact_created":false})
    );
    err.exit_code()
}

fn run(cli: Cli) -> Result<ExitCode, CollectorError> {
    let color_mode = should_use_color(cli.no_color);
    match cli.command {
        Command::Doctor { json, model_dir } => {
            let report = run_doctor(model_dir.as_deref());
            if json {
                write_stdout_line(&serde_json::to_string_pretty(&report)?)?;
            } else {
                write_stdout_all(&format_human_table(&report))?;
            }
            if report.ready {
                Ok(ExitCode::Success)
            } else {
                Ok(ExitCode::Environment)
            }
        }
        Command::Explain { topic, json } => {
            let doc = get_explain(topic);
            if json {
                write_stdout_line(&serde_json::to_string_pretty(&doc)?)?;
            } else {
                write_stdout_all(&format_explain(&doc))?;
            }
            Ok(ExitCode::Success)
        }
        Command::Capabilities { json: _ } => {
            let caps = capabilities();
            write_stdout_line(&serde_json::to_string_pretty(&caps)?)?;
            Ok(ExitCode::Success)
        }
        Command::Discover(args) => {
            let DiscoverArgs {
                allow_roots,
                claude_dir,
                codex_dir,
                pi_dir,
                hermes_db,
                antigravity_dir,
                opencode_db,
                signals,
                json,
            } = *args;
            let roots = AllowRoots::try_new(&allow_roots)?;
            let mut opts = DiscoverOptions::with_defaults(
                claude_dir,
                codex_dir,
                pi_dir,
                hermes_db,
                antigravity_dir,
                opencode_db,
            );
            opts.signals = signals;
            let report = discover_sessions(&roots, &opts)?;
            if json {
                write_stdout_line(&serde_json::to_string_pretty(&report)?)?;
            } else {
                write_stdout_all(&format_discovery_table(&report))?;
            }
            Ok(ExitCode::Success)
        }
        Command::Search(args) => {
            let SearchArgs {
                query,
                query_flag,
                allow_roots,
                regex,
                ignore_case,
                harnesses,
                origins,
                coding_only,
                has_tool_errors,
                ended_on_tool_error,
                stop_reasons,
                min_user_turns,
                since,
                limit,
                sort,
                claude_dir,
                codex_dir,
                pi_dir,
                hermes_db,
                antigravity_dir,
                opencode_db,
                json,
            } = *args;
            let roots = AllowRoots::try_new(&allow_roots)?;
            let since_unix_secs = match since.as_deref() {
                Some(spec) => Some(parse_since_now(spec)?),
                None => None,
            };
            let discover = DiscoverOptions::with_defaults(
                claude_dir,
                codex_dir,
                pi_dir,
                hermes_db,
                antigravity_dir,
                opencode_db,
            );
            let opts = SearchOptions {
                discover,
                query: query.or(query_flag),
                regex,
                ignore_case,
                harnesses,
                origins,
                coding_only,
                has_tool_errors,
                ended_on_tool_error,
                stop_reasons,
                min_user_turns,
                since_unix_secs,
                limit,
                sort,
            };
            let report = search_sessions(&roots, &opts)?;
            if json {
                write_stdout_line(&serde_json::to_string_pretty(&report)?)?;
            } else {
                write_stdout_all(&format_search_table(&report))?;
            }
            Ok(ExitCode::Success)
        }
        Command::Triage(args) => {
            let TriageArgs {
                input,
                input_flag,
                model,
                tau,
                tau_none,
                no_tier0,
                escalations_only,
                json,
            } = *args;
            let input = input
                .or(input_flag)
                .ok_or_else(|| CollectorError::InvalidInput {
                    message: "missing input path for `triage`".to_owned(),
                    hint: "pass `<INPUT>` or `--input <FILE>` (or `-` for stdin)".to_owned(),
                })?;
            let policy = TriagePolicy::try_new(tau, tau_none, !no_tier0)?;
            let (raw_jsonl, input_label) = if input.as_os_str() == "-" {
                let mut buf = String::new();
                std::io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| CollectorError::io(&input, e))?;
                (buf, "<stdin>".to_owned())
            } else {
                let buf = fs::read_to_string(&input).map_err(|e| CollectorError::io(&input, e))?;
                (buf, input.display().to_string())
            };
            let spans = load_spans_from_jsonl(&raw_jsonl)?;
            let (triage_model, model_source) = match model {
                Some(path) => (
                    LocalSpanTriageModel::load_json(&path)?,
                    path.display().to_string(),
                ),
                None => (
                    LocalSpanTriageModel::default_builtin(),
                    "builtin".to_owned(),
                ),
            };
            let report = triage_spans(
                &spans,
                &triage_model,
                &policy,
                input_label,
                model_source,
                escalations_only,
            );
            if json {
                write_stdout_line(&serde_json::to_string_pretty(&report)?)?;
            } else {
                write_stdout_all(&format_triage_table(&report))?;
            }
            Ok(ExitCode::Success)
        }
        Command::Assess(args) => {
            let AssessArgs { input, json } = *args;
            // No source-controlled diagnostics on an agent's preflight channel.
            match assess_source(&input, None) {
                Ok((_, _, report)) => print_assessment(&report, json),
                Err(err) if json => Ok(print_json_error(&err)),
                Err(err) => Err(err),
            }
        }
        Command::Prepare(args) => {
            let PrepareArgs {
                input,
                keep_reviewed,
                out,
                workspace,
                credential_profile,
                atif,
                json,
            } = *args;
            let (roots, trace, assessment) = match assess_source(&input, keep_reviewed.as_deref()) {
                Ok(v) => v,
                Err(err) if json => return Ok(print_json_error(&err)),
                Err(err) => return Err(err),
            };
            let Some(redacted) = trace else {
                return print_assessment(&assessment, json);
            };
            let TraceInput {
                source, session, ..
            } = input;
            let package_res = package_envelope_v1(
                &redacted,
                &out,
                PackageOptions {
                    emit_atif: atif,
                    credential_profile,
                },
            );

            // If --workspace is provided, record ready or held status atomically.
            if let Some(ws_dir) = &workspace {
                let ws = Workspace::new(ws_dir);
                let sid = derive_session_id(redacted.harness.as_str(), &source, session.as_deref());
                let project_root = roots.paths().into_iter().next();
                match &package_res {
                    Ok(res) => {
                        let mut prepared_jsonl = Vec::new();
                        for rec in &redacted.records {
                            serde_json::to_writer(&mut prepared_jsonl, rec)?;
                            prepared_jsonl.push(b'\n');
                        }
                        let report_bytes = serde_json::to_vec_pretty(res)?;
                        if res.held_for_review {
                            ws.record_held(RecordHeldInput {
                                session_id: &sid,
                                agent: redacted.harness.as_str(),
                                source_path: &source,
                                hold_reasons: vec!["ignored_file_reference_omitted".to_owned()],
                                hold_origin: HoldOrigin::Review,
                                project: project_root,
                                artifact_bytes: Some(&prepared_jsonl),
                                report_bytes: Some(&report_bytes),
                                archive_sha256: Some(&res.archive_sha256),
                                event_count: redacted.records.len(),
                                omission_counts: res.omissions.clone(),
                                finding_counts: assessment.counts(),
                            })?;
                        } else {
                            ws.record_prepared(RecordPreparedInput {
                                session_id: &sid,
                                agent: redacted.harness.as_str(),
                                source_path: &source,
                                artifact_bytes: &prepared_jsonl,
                                report_bytes: &report_bytes,
                                archive_sha256: Some(&res.archive_sha256),
                                event_count: redacted.records.len(),
                                omission_counts: res.omissions.clone(),
                                finding_counts: assessment.counts(),
                                project: project_root,
                            })?;
                        }
                    }
                    Err(CollectorError::SafetyBlock { code, message, .. }) => {
                        let origin = if code.contains("gitleaks") {
                            HoldOrigin::MandatoryGitleaks
                        } else {
                            HoldOrigin::Review
                        };
                        let _ = ws.record_held(RecordHeldInput {
                            session_id: &sid,
                            agent: redacted.harness.as_str(),
                            source_path: &source,
                            hold_reasons: vec![format!("{code}: {message}")],
                            hold_origin: origin,
                            project: project_root,
                            artifact_bytes: None,
                            report_bytes: None,
                            archive_sha256: None,
                            event_count: redacted.records.len(),
                            omission_counts: redacted.omissions.clone(),
                            finding_counts: assessment.counts(),
                        });
                    }
                    Err(_) => {}
                }
            }

            let result = match package_res {
                Ok(res) => res,
                Err(err) if json => return Ok(print_json_error(&err)),
                Err(err) => return Err(err),
            };

            if json {
                let mut summary = serde_json::to_value(&result)?;
                summary["privacy"] = assessment.report(true);
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                print!("{}", assessment.describe());
                println!("Prepared envelope-v1: {}", result.envelope_id);
                println!(
                    "  Archive:     {} ({} bytes)",
                    result.archive_path.display(),
                    result.archive_bytes
                );
                if let Some(atif_p) = &result.atif_path {
                    println!("  ATIF v2.0:   {}", atif_p.display());
                }
                println!(
                    "  Harness:     {} ({} records)",
                    result.primary_harness, result.record_count
                );
                println!("  Detector:    {}", result.detector);
                println!(
                    "  Gitleaks:    PASS (0 findings, v{})",
                    result.gitleaks.version
                );
                println!(
                    "  TruffleHog:  {:?} ({})",
                    result.trufflehog.status, result.trufflehog.detail
                );
                if result.held_for_review {
                    println!("  Review note: HELD FOR REVIEW (ignored-file reference omitted)");
                }
            }
            Ok(ExitCode::Success)
        }
        Command::Submit(args) => {
            let SubmitArgs {
                envelope,
                targets,
                experimental_tc_server,
                dry_run,
                credential_profile,
                workspace,
                tc_server,
                tc_token_file,
                allow_tc_upload,
                tc_pipeline_manifest,
                hf_target,
                hf_hub_origin,
                hf_token_file,
                hf_use_env_token,
                allow_hf_upload,
                hf_visibility,
                allow_public_hf,
                hf_create_pr,
                hf_revision,
                hf_derivative_format,
                json,
            } = *args;
            let (run_tc, run_hf) = TargetSelection::resolve(&targets);
            if run_tc && !experimental_tc_server {
                return Err(CollectorError::InvalidInput {
                    message: "The hosted Trace Collective archive is not live yet (coming soon)."
                        .to_owned(),
                    hint: "Use `--target hf` to share to Hugging Face or `prepare --atif` for ATIF v2.0 export today; pass `--experimental-tc-server` (or set `TC_ENABLE_HOSTED_TARGET=1`) to test against a local or staging server.".to_owned(),
                });
            }
            let mode = if dry_run {
                SubmitMode::DryRun
            } else {
                SubmitMode::Live
            };

            // Pre-parse and validate HF target BEFORE reading ANY credentials (including
            // `--tc-token-file` on `--target both`!) so unsupported live HF Buckets fail
            // closed with zero credential reads and zero HTTP calls.
            let parsed_hf_target = if run_hf {
                let raw_target = hf_target.ok_or_else(|| CollectorError::InvalidInput {
                    message: "`--hf-target` is required when targeting Hugging Face".to_owned(),
                    hint: "pass `--hf-target hf://datasets/<owner>/<repo>` (or `hf://buckets/<owner>/<bucket>` with `--dry-run`)".to_owned(),
                })?;
                let parsed: HfTarget = raw_target.parse()?;
                if mode == SubmitMode::Live
                    && parsed.surface == trace_collector::upload_hf::HfSurface::Bucket
                {
                    return Err(CollectorError::InvalidInput {
                        message: format!(
                            "live Hugging Face Storage Bucket upload (`hf://buckets/{}/{}`) is not yet supported (official HF Buckets require Xet `/batch` upload)",
                            parsed.owner, parsed.name
                        ),
                        hint: "use `hf://datasets/<owner>/<repo>` for non-LFS trace uploads, `--dry-run` for offline planning, or `prepare --atif` for local export".to_owned(),
                    });
                }
                Some(parsed)
            } else {
                None
            };

            let tc_target = if run_tc {
                let bearer_token = if mode == SubmitMode::Live {
                    match &tc_token_file {
                        Some(path) => Some(read_private_token_file(path, "Trace Collective")?),
                        None => None,
                    }
                } else {
                    // --dry-run strictly never reads credentials.
                    None
                };
                let manifest = match &tc_pipeline_manifest {
                    Some(path) => {
                        let bytes = fs::read(path).map_err(|e| CollectorError::io(path, e))?;
                        Some(serde_json::from_slice(&bytes)?)
                    }
                    None => None,
                };
                let mut tc_cfg = TcUploadConfig::new(tc_server, &workspace);
                tc_cfg.fetch_capabilities = mode == SubmitMode::Live;
                Some(TcSubmitTarget {
                    config: tc_cfg,
                    allow_tc_upload,
                    bearer_token,
                    client_pipeline_manifest: manifest,
                })
            } else {
                None
            };

            let hf_submit = if let Some(parsed_target) = parsed_hf_target {
                let mut hf_cfg = HfUploadConfig::new(parsed_target);
                hf_cfg.hub_origin = hf_hub_origin;
                hf_cfg.visibility = hf_visibility;
                hf_cfg.allow_hf_upload = allow_hf_upload;
                hf_cfg.allow_public_hf = allow_public_hf;
                hf_cfg.create_pr = hf_create_pr;
                hf_cfg.revision = hf_revision;
                hf_cfg.derivative_format = hf_derivative_format;
                hf_cfg.credential_profile = credential_profile;

                let hf_token = if mode == SubmitMode::Live {
                    if let Some(path) = &hf_token_file {
                        Some(read_private_token_file(path, "Hugging Face")?)
                    } else if hf_use_env_token {
                        env::var("HF_TOKEN")
                            .ok()
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                    } else {
                        None
                    }
                } else {
                    // --dry-run strictly never reads credentials.
                    None
                };

                Some(HfSubmitTarget {
                    config: hf_cfg,
                    hf_token,
                })
            } else {
                None
            };

            let request = SubmitRequest {
                archive_path: envelope,
                workspace_dir: workspace,
                mode,
                credential_profile,
                tc: tc_target,
                hf: hf_submit,
            };

            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|e| CollectorError::Network {
                    code: "tokio_runtime_init_failed",
                    message: format!("failed to start async runtime: {e}"),
                    hint: "retry `submit`".to_owned(),
                })?;

            let live_transport: Option<Arc<dyn HttpTransport>> = if mode == SubmitMode::Live {
                Some(Arc::new(ReqwestTransport::try_new()?))
            } else {
                None
            };
            let tc_transport = if run_tc { live_transport.clone() } else { None };
            let hf_transport = if run_hf { live_transport } else { None };

            let (code, report) =
                runtime.block_on(execute_submit(&request, tc_transport, hf_transport))?;

            if json {
                write_stdout_line(&serde_json::to_string_pretty(&report)?)?;
            } else {
                write_stdout_all(&format_submit_human(&report))?;
            }
            Ok(code)
        }
        Command::Workspace { action } => run_workspace(action),
        Command::Review {
            target,
            workspace,
            non_interactive,
            json,
        } => {
            let mut session = load_review_target(&target, &workspace)?;
            let mode = if json {
                ReviewOutputMode::Json
            } else if non_interactive {
                ReviewOutputMode::NonInteractiveText
            } else {
                ReviewOutputMode::InteractiveTty
            };
            let (output, code) = run_review(&mut session, mode, color_mode)?;
            if let Some(text) = output {
                if text.ends_with('\n') {
                    write_stdout_all(&text)?;
                } else {
                    write_stdout_line(&text)?;
                }
            }
            Ok(code)
        }
    }
}

fn run_workspace(action: WorkspaceCommand) -> Result<ExitCode, CollectorError> {
    match action {
        WorkspaceCommand::List {
            ready,
            held,
            rejected,
            workspace,
            json,
        } => {
            let mut statuses = Vec::new();
            if ready {
                statuses.push(SessionStatus::Ready);
            }
            if held {
                statuses.push(SessionStatus::Held);
            }
            if rejected {
                statuses.push(SessionStatus::Rejected);
            }
            let ws = Workspace::new(&workspace);
            let filter = if statuses.is_empty() {
                None
            } else {
                Some(statuses.as_slice())
            };
            let items = ws.list_sessions(filter)?;
            if json {
                let payload = json!({
                    "workspace": ws.root().display().to_string(),
                    "count": items.len(),
                    "sessions": items,
                });
                write_stdout_line(&serde_json::to_string_pretty(&payload)?)?;
            } else {
                write_stdout_all(&format_sessions_table(&items))?;
            }
            Ok(ExitCode::Success)
        }
        WorkspaceCommand::Grep {
            pattern,
            ignore_case,
            workspace,
            json,
        } => {
            let ws = Workspace::new(&workspace);
            let sensitivity = if ignore_case {
                CaseSensitivity::Insensitive
            } else {
                CaseSensitivity::Sensitive
            };
            let matches = ws.grep_prepared(&pattern, sensitivity)?;
            if json {
                let payload = json!({
                    "pattern": pattern,
                    "searched": "prepared_only",
                    "count": matches.len(),
                    "matches": matches,
                });
                write_stdout_line(&serde_json::to_string_pretty(&payload)?)?;
            } else {
                write_stdout_all(&format_grep_table(&matches))?;
            }
            Ok(ExitCode::Success)
        }
        WorkspaceCommand::Reject {
            session_id,
            reason,
            workspace,
            json,
        } => {
            let ws = Workspace::new(&workspace);
            let record = ws.reject(&session_id, reason.as_deref())?;
            if json {
                let payload = json!({
                    "status": "rejected",
                    "session_id": record.session_id,
                    "reason": record.reject_reason,
                    "uploaded": false,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                let suffix = match &record.reject_reason {
                    Some(r) => format!(" ({r})"),
                    None => String::new(),
                };
                println!(
                    "Rejected session {}{suffix}. Staged artifacts removed.",
                    record.session_id
                );
            }
            Ok(ExitCode::Success)
        }
        WorkspaceCommand::Approve {
            session_id,
            archive_sha256,
            workspace,
            json,
        } => {
            let ws = Workspace::new(&workspace);
            let record = ws.approve_review_hold(&session_id, &archive_sha256)?;
            if json {
                let payload = json!({
                    "status": "approved",
                    "session_id": record.session_id,
                    "approved_archive_sha256": record.approved_archive_sha256,
                    "reviewed": record.reviewed,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "Approved review hold for session {} (archive {}).",
                    record.session_id,
                    record.approved_archive_sha256.as_deref().unwrap_or("")
                );
            }
            Ok(ExitCode::Success)
        }
    }
}

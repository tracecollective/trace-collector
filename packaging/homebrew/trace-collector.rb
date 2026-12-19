class TraceCollector < Formula
  desc "Offline-first CLI for preparing, redacting, reviewing, and donating coding-agent traces"
  homepage "https://tracecollective.org"
  version "__VERSION__"
  license "MIT"

  depends_on "gitleaks"

  on_macos do
    on_arm do
      url "https://github.com/tracecollective/trace-collector/releases/download/__TAG__/trace-collector-__TAG__-aarch64-apple-darwin.tar.gz"
      sha256 "__SHA256_AARCH64_APPLE_DARWIN__"
    end
    on_intel do
      url "https://github.com/tracecollective/trace-collector/releases/download/__TAG__/trace-collector-__TAG__-x86_64-apple-darwin.tar.gz"
      sha256 "__SHA256_X86_64_APPLE_DARWIN__"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/tracecollective/trace-collector/releases/download/__TAG__/trace-collector-__TAG__-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "__SHA256_AARCH64_UNKNOWN_LINUX_GNU__"
    end
    on_intel do
      url "https://github.com/tracecollective/trace-collector/releases/download/__TAG__/trace-collector-__TAG__-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "__SHA256_X86_64_UNKNOWN_LINUX_GNU__"
    end
  end

  def install
    bin.install "trace-collector"
  end

  def caveats
    <<~EOS
      Run `trace-collector doctor` to verify Gitleaks, CPU SIMD tier, and offline PII model weights.
      Place `nekomimi-llc/egemma-pii-secrets` weights in:
        ~/.cache/trace-collective/egemma-pii-secrets
      or pass `--model-dir` / set `TRACE_COLLECTOR_MODEL_DIR`.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/trace-collector --version")
  end
end

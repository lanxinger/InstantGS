class InstantgsMetal < Formula
  desc "Apple Silicon (Metal 4.1, macOS 27+) port of InstantGS 3D Gaussian Splatting trainer & viewer"
  homepage "https://github.com/lanxinger/InstantGS"
  url "https://github.com/lanxinger/InstantGS/archive/refs/tags/v0.7.0-metal.tar.gz"
  sha256 "7ad17f1966ee9ee4225f418de4af8a955f3767c6443be0aae60725ffc0d46cbd"
  head "https://github.com/lanxinger/InstantGS.git", branch: "main"
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on :macos
  depends_on "cmake" => :build
  depends_on "ninja" => :build
  depends_on "webp" => :build
  depends_on "glfw"

  def install
    system "cmake", "-S", ".", "-B", "build", "-G", "Ninja",
           "-DINSTANTGS_BUILD_TESTS=OFF",
           "-DINSTANTGS_BUILD_PYTHON=OFF",
           *std_cmake_args
    system "cmake", "--build", "build", "--target", "instantgs-train", "instantgs-viewer", "-j"

    libexec.install "build/instantgs-train", "build/instantgs-viewer", "build/instantgs_metal.metallib"
    libexec.install "build/fonts" if File.directory?("build/fonts")

    bin.install_symlink libexec/"instantgs-train"
    bin.install_symlink libexec/"instantgs-viewer"
  end

  test do
    assert_match "instantgs-train", shell_output("#{bin}/instantgs-train --help")
    assert_match "instantgs-viewer", shell_output("#{bin}/instantgs-viewer --help")
  end
end

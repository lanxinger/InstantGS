class InstantgsMetal < Formula
  desc "Plinth Splat — Apple Silicon (Metal 4.1, macOS 27+) 3D Gaussian Splatting trainer & viewer"
  homepage "https://github.com/lanxinger/plinth-splat"
  url "https://github.com/lanxinger/plinth-splat/archive/refs/tags/v1.4.0.tar.gz"
  sha256 "f86a07759487ebc71631a747867d216608a777ee76f8e7945a6f9e45018614cd"
  head "https://github.com/lanxinger/plinth-splat.git", branch: "main"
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
    system "cmake", "--build", "build", "--target", "instantgs-train", "instantgs-viewer", "instantgs-heic-extract", "instantgs-vision-mask", "-j"

    libexec.install "build/instantgs-train", "build/instantgs-viewer", "build/instantgs-heic-extract", "build/instantgs-vision-mask", "build/instantgs_metal.metallib"
    libexec.install "build/fonts" if File.directory?("build/fonts")

    bin.install_symlink libexec/"instantgs-train"
    bin.install_symlink libexec/"instantgs-viewer"
    bin.install_symlink libexec/"instantgs-heic-extract"
    bin.install_symlink libexec/"instantgs-vision-mask"
  end

  test do
    assert_match "instantgs-train", shell_output("#{bin}/instantgs-train --help")
    assert_match "instantgs-viewer", shell_output("#{bin}/instantgs-viewer --help")
    assert_match "instantgs-heic-extract", shell_output("#{bin}/instantgs-heic-extract --help")
    assert_match "instantgs-vision-mask", shell_output("#{bin}/instantgs-vision-mask --help 2>&1")
  end
end

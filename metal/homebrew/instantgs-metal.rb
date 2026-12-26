class InstantgsMetal < Formula
  desc "Plinth Splat — Apple Silicon (Metal 4.1, macOS 27+) 3D Gaussian Splatting trainer & viewer"
  homepage "https://github.com/lanxinger/plinth-splat"
  url "https://github.com/lanxinger/plinth-splat/archive/refs/tags/v1.1.0.tar.gz"
  sha256 "12ceb1ba3ce9e4f4fdb5ce7a0f0e6d2df3cab17d5225a3388bd753462985ab82"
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
    system "cmake", "--build", "build", "--target", "instantgs-train", "instantgs-viewer", "instantgs-heic-extract", "-j"

    libexec.install "build/instantgs-train", "build/instantgs-viewer", "build/instantgs-heic-extract", "build/instantgs_metal.metallib"
    libexec.install "build/fonts" if File.directory?("build/fonts")

    bin.install_symlink libexec/"instantgs-train"
    bin.install_symlink libexec/"instantgs-viewer"
    bin.install_symlink libexec/"instantgs-heic-extract"
  end

  test do
    assert_match "instantgs-train", shell_output("#{bin}/instantgs-train --help")
    assert_match "instantgs-viewer", shell_output("#{bin}/instantgs-viewer --help")
    assert_match "instantgs-heic-extract", shell_output("#{bin}/instantgs-heic-extract --help")
  end
end

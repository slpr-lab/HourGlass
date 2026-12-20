# This file is the flake of kernel-builder's project template (`kernel-builder init`; the file
# kernel-builder/src/init/templates/flake.nix of https://github.com/huggingface/kernels, Apache License 2.0)
# with this project's description, and with its input set to the kernel-builder release v0.19.1, which
# flake.lock fixes to one commit.
{
  description = "HourGlass inference kernels, built with kernel-builder";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels/v0.19.1";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}

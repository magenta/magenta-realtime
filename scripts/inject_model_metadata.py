#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Inject or update metadata in an already exported MLX model's state file."""

import argparse
import os
import pathlib
import mlx.core as mx

def main():
    parser = argparse.ArgumentParser(description="Inject metadata into a model's _state.safetensors file.")
    parser.add_argument("path", type=str, help="Path to the model directory or the _state.safetensors file.")

    # Flags to set
    parser.add_argument("--sig-scales", type=int, help="Set signature_num_float_scales (number of float scales expected).")
    parser.add_argument("--sig-negs", type=int, help="Set signature_num_negative_inputs (number of negative inputs expected).")
    parser.add_argument("--sig-has-dad-alpha", choices=["true", "false"], help="Set signature_has_dad_alpha capability.")
    parser.add_argument("--output-tokens", choices=["true", "false"], help="Set output_tokens (loopback) capability.")

    # Custom metadata
    parser.add_argument("--set", nargs=2, action="append", metavar=("KEY", "VALUE"),
                        help="Set custom metadata key-value pair. Can be specified multiple times.")

    parser.add_argument("--force", action="store_true", help="Force saving even if no metadata updates are requested (useful to mark a model as probed but having no special capabilities).")

    args = parser.parse_args()

    path = pathlib.Path(args.path).resolve()
    state_file = None

    if path.is_dir():
        # Try to deduce the state file name from directory name
        basename = path.name
        state_file = path / f"{basename}_state.safetensors"
        if not state_file.exists():
            # Fallback: find any .safetensors file
            safetensors = list(path.glob("*_state.safetensors"))
            if safetensors:
                state_file = safetensors[0]
            else:
                print(f"Error: Could not find _state.safetensors in {path}")
                return
    elif path.is_file():
        state_file = path
    else:
        print(f"Error: Path {path} does not exist.")
        return

    if not state_file.exists():
        print(f"Error: State file {state_file} does not exist.")
        return

    print(f"Loading state file: {state_file}")

    try:
        # Load arrays and existing metadata
        res = mx.load(str(state_file), return_metadata=True)
        if isinstance(res, tuple):
            arrays, metadata = res
        else:
            arrays = res
            metadata = {}
            print("Warning: No existing metadata found in file.")
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    print("Current Metadata:")
    for k, v in metadata.items():
        print(f"  {k}: {v}")

    # Update metadata
    updated = False

    if args.force:
        print("Clearing existing metadata due to --force.")
        metadata = {}
        updated = True

    if args.sig_scales is not None:
        metadata["signature_num_float_scales"] = str(args.sig_scales)
        updated = True
    elif args.force and "signature_num_float_scales" not in metadata:
        metadata["signature_num_float_scales"] = "0"
        updated = True

    if args.sig_negs is not None:
        metadata["signature_num_negative_inputs"] = str(args.sig_negs)
        updated = True
    elif args.force and "signature_num_negative_inputs" not in metadata:
        metadata["signature_num_negative_inputs"] = "0"
        updated = True

    if args.sig_has_dad_alpha:
        metadata["signature_has_dad_alpha"] = args.sig_has_dad_alpha
        updated = True
    elif args.force and "signature_has_dad_alpha" not in metadata:
        metadata["signature_has_dad_alpha"] = "false"
        updated = True

    if args.output_tokens:
        metadata["output_tokens"] = args.output_tokens
        updated = True
    elif args.force and "output_tokens" not in metadata:
        metadata["output_tokens"] = "false"
        updated = True

    if args.set:
        for k, v in args.set:
            metadata[k] = v
            updated = True

    if not updated and not args.force:
        print("\nNo updates requested. Exiting.")
        return

    print("\nUpdated Metadata:")
    for k, v in metadata.items():
        print(f"  {k}: {v}")

    # Save back
    print(f"\nSaving updated state to: {state_file}")
    try:
        # Ensure all values are strings as required by safetensors
        str_metadata = {str(k): str(v) for k, v in metadata.items()}
        mx.save_safetensors(str(state_file), arrays, metadata=str_metadata)
        print("Success!")
    except Exception as e:
        print(f"Error saving file: {e}")

if __name__ == "__main__":
    main()

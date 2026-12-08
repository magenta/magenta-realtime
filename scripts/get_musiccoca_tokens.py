#!/usr/bin/env python3
"""
Quickly get the 12 MusicCoCa tokens for a text prompt.
"""

import argparse
import numpy as np
import sys
import os

# Add repo root to path to ensure magenta_rt is importable
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from magenta_rt import musiccoca
    from magenta_rt import paths
    from magenta_rt import audio
except ImportError:
    print("Error: Could not import magenta_rt. Make sure you are running this from the repo root or have installed the package.", file=sys.stderr)
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Get MusicCoCa tokens for a text prompt or audio file.")
    parser.add_argument("prompt", type=str, nargs='?', help="The text prompt to encode (optional if --audio is used).")
    parser.add_argument("--audio", type=str, help="Path to an audio file to encode.")
    parser.add_argument("--use-mapper", action="store_true", help="Map text embedding to audio-space (if mapper.tflite exists).")
    parser.add_argument("--mv212", action="store_true", help="Use MV212 models from resources/musiccoca_mv212 instead of default.")
    args = parser.parse_args()

    if not args.prompt and not args.audio:
        parser.print_help()
        sys.exit(1)
    
    if args.prompt and args.audio:
        print("Error: Specify either a text prompt or an audio file, not both.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading MusicCoCa model...", file=sys.stderr)
    try:
        resource_dir = None
        if args.mv212:
            resource_dir = paths.resources_dir() / "musiccoca_mv212"
            print(f"Using MV212 resources from: {resource_dir}", file=sys.stderr)
        
        style_model = musiccoca.MusicCoCa(resource_dir=resource_dir)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        print("Make sure you have downloaded the resources (musiccoca TFLite models) to the appropriate folder in ~/Documents/Magenta/magenta-rt-v3/resources/", file=sys.stderr)
        sys.exit(1)

    if args.prompt:
        print(f"Encoding prompt: '{args.prompt}' (use_mapper={args.use_mapper})", file=sys.stderr)
        embedding = style_model.embed(args.prompt, use_mapper=args.use_mapper)
        tokens = style_model.tokenize(embedding)
        print_results(args.prompt, tokens)
    else:
        print(f"Loading audio file: {args.audio}", file=sys.stderr)
        try:
            waveform = audio.Waveform.from_file(args.audio)
        except Exception as e:
            print(f"Error loading audio file: {e}", file=sys.stderr)
            sys.exit(1)
        
        print(f"Audio duration: {waveform.seconds:.2f} seconds", file=sys.stderr)
        
        # embed with pool_across_time=False to get per-segment embeddings
        embeddings = style_model.embed(waveform, pool_across_time=False)
        tokens = style_model.tokenize(embeddings)
        
        # tokens shape will be (num_clips, rvq_depth)
        num_clips = tokens.shape[0]
        print(f"Split into {num_clips} segments of 10 seconds.", file=sys.stderr)
        
        for i in range(num_clips):
            segment_tokens = tokens[i]
            print_results(f"{args.audio} [Segment {i+1}/{num_clips}]", segment_tokens)

def print_results(label, tokens):
    # Flatten and convert to list
    token_list = tokens.flatten().tolist()
    
    print("\n--- Results ---")
    print(f"Source: {label}")
    print(f"Tokens: {token_list}")
    
    # Also print as C++ initializer list for convenience
    cpp_list = ", ".join(map(str, token_list))
    print(f"C++:    {{{cpp_list}}}")

if __name__ == "__main__":
    main()

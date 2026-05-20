"""CLI entrypoint for yt-agent."""

import argparse
import sys

from yt_agent.agent import YtAgent


def main():
    parser = argparse.ArgumentParser(
        description="Ask questions about YouTube videos using a local LLM"
    )
    parser.add_argument("video", help="YouTube video URL or ID")
    parser.add_argument(
        "--model", "-m", required=True, help="Path to GGUF model file"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4000,
        help="Characters per transcript chunk (default: 4000)",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Interactive mode: ask multiple questions",
    )
    parser.add_argument(
        "--question",
        "-q",
        help="Single question to ask (non-interactive mode)",
    )

    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    agent = YtAgent(args.model)

    print(f"Fetching transcript for: {args.video}")
    n_chunks = agent.load_video(args.video, chunk_size=args.chunk_size)
    print(f"Transcript split into {n_chunks} chunk(s)")

    if args.interactive:
        print("\nInteractive mode. Type 'quit' to exit.\n")
        while True:
            try:
                question = input("Question: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            print("\nThinking...\n")
            answer = agent.ask(question)
            print(f"Answer: {answer}\n")
    elif args.question:
        answer = agent.ask(args.question)
        print(f"\nAnswer: {answer}")
    else:
        print("\nUse --interactive (-i) or --question (-q) to ask something.")
        sys.exit(1)


if __name__ == "__main__":
    main()

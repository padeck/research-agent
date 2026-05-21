"""CLI entrypoint for the research agent."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn

from core.model import load_model
from research_agent.config import Config
from research_agent.qa_agent import QAAgent
from research_agent.researcher import Researcher
from research_agent.session import Session, list_sessions
from research_agent.synthesizer import synthesize, report_to_markdown, report_to_json
from research_agent.answer import answer_to_markdown, answer_to_json

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Research agent: answer questions with adaptive research depth",
    )
    parser.add_argument("question", nargs="?", help="Question to research (or topic in --research mode)")
    parser.add_argument("--model", "-m", required=True, help="Path to GGUF model file")
    parser.add_argument("--config", "-c", help="Path to config file (default: research_config.yaml)")
    parser.add_argument("--research", action="store_true", help="Research mode: generate topic report instead of QA")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--output", "-o", choices=["markdown", "json"], help="Output format")
    parser.add_argument("--output-file", help="Save output to file")
    parser.add_argument("--resume", help="Resume a session by ID")
    parser.add_argument("--list-sessions", action="store_true", help="List saved sessions")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    if args.list_sessions:
        _list_sessions(args)
        return

    if not args.question and not args.resume:
        parser.error("question is required (or use --resume)")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    config = Config.from_file(args.config)

    overrides = {}
    if args.output:
        overrides["output"] = {"format": args.output}
    config = config.apply_overrides(overrides)

    if not config.model.path:
        config.model.path = args.model

    llm = load_model(
        model_path=config.model.path,
        n_ctx=config.model.n_ctx,
        n_gpu_layers=config.model.n_gpu_layers,
    )

    if args.resume:
        session = Session.load(args.resume, Path(config.session.directory))
        console.print(f"[yellow]Resuming session: {session.topic}[/yellow]")
    else:
        session = None

    if args.interactive:
        _interactive_mode(llm, config, session, args.research)
    elif args.research:
        _research_mode(llm, config, args.question, session, args.output_file, args.output)
    else:
        _qa_mode(llm, config, args.question, args.output_file, args.output)


def _qa_mode(llm, config, question, output_file, output_format):
    console.print(f"[bold cyan]Researching:[/bold cyan] {question}\n")

    agent = QAAgent(llm, config, question)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Classifying question complexity...", total=1, completed=0)

        stage_messages = {
            "classifying": "[cyan]Classifying question complexity...[/cyan]",
            "researching": "[cyan]Researching (iterative evidence gathering)...[/cyan]",
            "synthesizing answer": "[green]Synthesizing answer...[/green]",
        }

        def on_progress(stage, current, total):
            desc = stage_messages.get(stage, f"[cyan]{stage}...[/cyan]")
            if stage == "researching" and total > 0:
                progress.update(task, description=desc, total=total, completed=current)
            else:
                progress.update(task, description=desc)

        answer = agent.run(progress_callback=on_progress)
        progress.update(task, completed=total if 'total' in dir() else 1)

    fmt = output_format or config.output.format
    if fmt == "json":
        output = answer_to_json(answer)
    else:
        output = answer_to_markdown(answer)

    if output_file:
        Path(output_file).write_text(output)
        console.print(f"\n[green]Answer saved to {output_file}[/green]")
    else:
        if fmt == "markdown":
            console.print(Markdown(output))
        else:
            console.print(output)


def _research_mode(llm, config, topic, existing_session, output_file, output_format):
    if existing_session and existing_session.is_resumable():
        session = existing_session
        console.print(f"[yellow]Resuming session: {session.topic}[/yellow]")
    else:
        session = Session.create(topic=topic, sub_questions=[])

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Researching...", total=session.total_count() or 1)

        def on_progress(idx, total):
            progress.update(task, completed=idx, total=total)
            sq = session.sub_questions[idx] if idx < len(session.sub_questions) else f"Sub-question {idx + 1}"
            progress.update(task, description=f"[cyan]{sq}[/cyan]")

        researcher = Researcher(llm, config, session)
        session = researcher.run(progress_callback=on_progress)

    console.print("\n[green]Research complete. Synthesizing report...[/green]\n")

    report = synthesize(llm, session)

    fmt = output_format or config.output.format
    if fmt == "json":
        output = report_to_json(report)
    else:
        output = report_to_markdown(report)

    if output_file:
        Path(output_file).write_text(output)
        console.print(f"[green]Report saved to {output_file}[/green]")
    else:
        if fmt == "markdown":
            console.print(Markdown(output))
        else:
            console.print(output)


def _interactive_mode(llm, config, existing_session, research_mode):
    mode_label = "Research" if research_mode else "QA"
    console.print(Panel(f"Interactive {mode_label} Mode", style="bold cyan"))
    console.print("Type a question (or topic in research mode), or 'quit' to exit.\n")

    session = existing_session

    while True:
        try:
            prompt = "Topic: " if research_mode else "Question: "
            user_input = console.input(f"[bold green]{prompt}[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Goodbye![/yellow]")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        if not user_input:
            continue

        if research_mode:
            _research_mode(llm, config, user_input, session, None, None)
        else:
            _qa_mode(llm, config, user_input, None, None)

        console.print("\n" + "=" * 60 + "\n")


def _list_sessions(args):
    session_dir = Path(Config.from_file(args.config).session.directory)
    sessions = list_sessions(session_dir)

    if not sessions:
        console.print("No saved sessions found.")
        return

    console.print(f"\n[bold]Saved Sessions ({len(sessions)}):[/bold]\n")
    for s in sessions:
        status_color = "green" if s["status"] == "completed" else "yellow"
        console.print(
            f"  [{status_color}]{s['id']}[/{status_color}]  "
            f"{s['topic'][:60]}  "
            f"({s['status']})  "
            f"[dim]{s['updated_at']}[/dim]"
        )
    console.print()


if __name__ == "__main__":
    main()

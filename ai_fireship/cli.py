"""
Beautiful CLI interface using Typer and Rich
"""

from .core.generator import VideoGenerator
import asyncio
from typing import Optional
from pathlib import Path

import typer
from rich.console import Console
from rich.prompt import Confirm, Prompt
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from typing_extensions import Annotated
from dotenv import load_dotenv

# Load environment variables early
load_dotenv()
load_dotenv('.env.local')


# Initialize CLI app
app = typer.Typer(
    name="fireship-gen",
    help="🚀 Generate Fireship-style videos from markdown using latest AI",
    add_completion=False,
    rich_markup_mode="rich"
)

console = Console()


@app.command()
def generate(
    input_file: Annotated[Path, typer.Argument(
        help="📄 Input markdown file path",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True
    )],
    output: Annotated[Optional[Path], typer.Option(
        "--output", "-o",
        help="📁 Output video file path (default: auto-generated)"
    )] = None,
    preview: Annotated[bool, typer.Option(
        "--preview", "-p",
        help="🔍 Show content analysis preview without generating video"
    )] = False,
    background_music: Annotated[Optional[Path], typer.Option(
        "--music", "-m",
        help="🎵 Background music file (MP3/WAV)",
        exists=True,
        file_okay=True
    )] = None,
    voice_style: Annotated[str, typer.Option(
        "--voice", "-v",
        help="🎙️ Voice style (energetic/professional/casual/tech_focused/narrative)"
    )] = "energetic",
    disable_memes: Annotated[bool, typer.Option(
        "--no-memes",
        help="🚫 Disable meme generation"
    )] = False,
    quality: Annotated[str, typer.Option(
        "--quality", "-q",
        help="📹 Video quality (low/medium/high/ultra)"
    )] = "ultra",
    target_duration: Annotated[Optional[str], typer.Option(
        "--target-duration", "-t",
        help="⏱️ Target total duration (e.g. '240', '4m', '2:30')"
    )] = None,
    fps: Annotated[int, typer.Option(
        "--fps",
        help="🎬 Video frame rate",
        min=24, max=120
    )] = 120,
    resolution: Annotated[str, typer.Option(
        "--resolution", "-r",
        help="📺 Video resolution (720p/1080p/1440p/4k)"
    )] = "4k",
    force: Annotated[bool, typer.Option(
        "--force", "-f",
        help="🔄 Overwrite existing output file"
    )] = False
):
    """
    🚀 Generate a Fireship-style video from markdown content

    Uses cutting-edge AI models:
    • gpt-5 for intelligent content analysis
    • ElevenLabs for high-quality voiceover
    • DALL-E 3 for dynamic image generation
    • Advanced video composition with effects
    """

    # Display welcome message
    _display_welcome()

    # Validate input
    if not input_file.exists():
        console.print(f"[red]❌ Input file not found: {input_file}[/red]")
        raise typer.Exit(1)

    if not input_file.suffix.lower() in ['.md', '.markdown']:
        console.print(
            f"[yellow]⚠️  Warning: {input_file} doesn't appear to be a markdown file[/yellow]")
        if not Confirm.ask("Continue anyway?"):
            raise typer.Exit(0)

    # Ensure required API keys exist
    import os
    openai_key = os.getenv("OPENAI_API_KEY", "")
    eleven_key = os.getenv("ELEVENLABS_API_KEY", "")
    if not openai_key or not eleven_key:
        console.print("[red]❌ Missing required API keys.[/red]")
        if not openai_key:
            console.print("- OPENAI_API_KEY is not set")
        if not eleven_key:
            console.print("- ELEVENLABS_API_KEY is not set")
        console.print(
            "\nSet them in your environment or .env/.env.local and try again.")
        raise typer.Exit(1)

    # Set output path
    if output is None:
        stem = input_file.stem
        output = input_file.parent / f"{stem}_fireship_video.mp4"

    # Check if output exists
    if output.exists() and not force:
        console.print(
            f"[yellow]⚠️  Output file already exists: {output}[/yellow]")
        if not Confirm.ask("Overwrite?"):
            raise typer.Exit(0)

    # Parse resolution
    resolution_map = {
        "720p": (1280, 720),
        "1080p": (1920, 1080),
        "1440p": (2560, 1440),
        "4k": (3840, 2160)
    }

    if resolution not in resolution_map:
        console.print(f"[red]❌ Invalid resolution: {resolution}[/red]")
        console.print(f"Available: {', '.join(resolution_map.keys())}")
        raise typer.Exit(1)

    width, height = resolution_map[resolution]

    # Helper to parse target duration like "240" or "4m" or "2:30"
    def _parse_target_duration(value: Optional[str]) -> Optional[int]:
        if not value:
            return None
        s = str(value).strip().lower()
        try:
            if ":" in s:
                parts = s.split(":")
                if len(parts) == 2:
                    minutes, seconds = int(parts[0]), int(parts[1])
                    return minutes * 60 + seconds
                if len(parts) == 3:
                    hours, minutes, seconds = int(
                        parts[0]), int(parts[1]), int(parts[2])
                    return hours * 3600 + minutes * 60 + seconds
            if s.endswith("m"):
                return int(float(s[:-1]) * 60)
            if s.endswith("s"):
                return int(float(s[:-1]))
            # plain seconds
            return int(float(s))
        except Exception:
            return None

    # Create configuration
    config = {
        "video_width": width,
        "video_height": height,
        "video_fps": fps,
        "video_quality": quality,
        "enable_meme_generation": not disable_memes,
        "voice_style": voice_style,
        "target_total_seconds": _parse_target_duration(target_duration),
    }

    try:
        # Initialize generator (it will load its own default config from environment)
        generator = VideoGenerator()

        # Override with CLI-specific settings
        generator.config.update(config)

        if preview:
            # Generate preview only
            console.print(
                f"\n🔍 [bold blue]Analyzing {input_file.name}...[/bold blue]")

            preview_data = asyncio.run(
                generator.generate_preview(str(input_file))
            )

            # Ask if user wants to proceed
            if Confirm.ask("\n🚀 Generate the full video?"):
                preview = False  # Continue to full generation
            else:
                console.print("👋 Preview complete. Exiting.")
                raise typer.Exit(0)

        if not preview:
            # Generate full video
            console.print(f"\n🎬 [bold green]Generating video...[/bold green]")
            console.print(f"📥 Input: [cyan]{input_file}[/cyan]")
            console.print(f"📤 Output: [cyan]{output}[/cyan]")
            console.print(
                f"🎥 Resolution: [yellow]{resolution} ({width}x{height})[/yellow]")
            console.print(f"🎞️  Frame Rate: [yellow]{fps} FPS[/yellow]")

            if background_music:
                console.print(
                    f"🎵 Background Music: [cyan]{background_music}[/cyan]")

            # Generate video
            result_path = asyncio.run(
                generator.generate_video(
                    str(input_file),
                    str(output),
                    str(background_music) if background_music else None
                )
            )

            # Display final result
            _display_completion(result_path)

    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️  Generation cancelled by user[/yellow]")
        raise typer.Exit(1)

    except Exception as e:
        console.print(f"\n[red]❌ Generation failed: {str(e)}[/red]")
        console.print(
            "\n💡 [dim]Tip: Make sure you have set OPENAI_API_KEY in your environment[/dim]")
        console.print(
            "[dim]Run 'fireship-gen config' to check your configuration[/dim]")
        raise typer.Exit(1)


@app.command()
def config():
    """
    ⚙️ Setup and manage configuration
    """

    console.print(
        "⚙️ [bold blue]AI Fireship Generator Configuration[/bold blue]\n")

    # Check current configuration
    import os
    from dotenv import load_dotenv
    load_dotenv()

    config_table = Table(title="Current Configuration", show_header=True)
    config_table.add_column("Setting", style="cyan", width=25)
    config_table.add_column("Value", style="green", width=30)
    config_table.add_column("Status", style="yellow", width=15)

    # API Keys
    openai_key = os.getenv("OPENAI_API_KEY", "")
    elevenlabs_key = os.getenv("ELEVENLABS_API_KEY", "")

    config_table.add_row(
        "OpenAI API Key",
        f"{'*' * 20}...{openai_key[-4:]}" if openai_key else "Not Set",
        "✅ Set" if openai_key else "❌ Missing"
    )

    config_table.add_row(
        "ElevenLabs API Key",
        f"{'*' * 20}...{elevenlabs_key[-4:]}" if elevenlabs_key else "Not Set",
        "✅ Set" if elevenlabs_key else "⚠️ Optional"
    )

    # Other settings
    config_table.add_row("Video Resolution", os.getenv(
        "VIDEO_WIDTH", "1920") + "x" + os.getenv("VIDEO_HEIGHT", "1080"), "✅")
    config_table.add_row("Video FPS", os.getenv("VIDEO_FPS", "60"), "✅")
    config_table.add_row("AI Model", os.getenv(
        "OPENAI_MODEL", "gpt-5-2024-08-06"), "✅")

    console.print(config_table)

    if not openai_key:
        console.print("\n[red]❌ OpenAI API key is required![/red]")
        console.print(
            "Set it in your environment: [cyan]export OPENAI_API_KEY=your_key_here[/cyan]")
        console.print("Or create a .env file in your project directory.")

    if not elevenlabs_key:
        console.print(
            "\n[yellow]⚠️ ElevenLabs API key not set - will use basic TTS[/yellow]")
        console.print(
            "For better voice quality: [cyan]export ELEVENLABS_API_KEY=your_key_here[/cyan]")

    console.print(
        "\n💡 [dim]Run 'fireship-gen generate --help' for usage options[/dim]")


@app.command()
def examples():
    """
    📚 Show example markdown files and usage patterns
    """

    console.print("📚 [bold blue]AI Fireship Generator Examples[/bold blue]\n")

    # Example 1: Basic tech tutorial
    example1 = """# JavaScript is Wild

## The Problem
JavaScript has some quirky behaviors that confuse developers.

```javascript
console.log([] + []); // ""
console.log({} + []); // 0
```

## The Solution
Just embrace the chaos and use TypeScript!
"""

    _show_example("Basic Tech Tutorial", example1, "javascript_tutorial.md")

    # Example 2: Framework comparison
    example2 = """# React vs Vue vs Angular

## React
Fast, flexible, but the ecosystem is crazy.

## Vue
Simple and elegant, perfect for beginners.

## Angular
Enterprise-ready but verbose as heck.

## The Verdict
Choose based on your team and project needs!
"""

    _show_example("Framework Comparison", example2, "framework_comparison.md")

    # Usage examples
    console.print("🚀 [bold green]Usage Examples:[/bold green]\n")

    usage_table = Table(show_header=True)
    usage_table.add_column("Command", style="cyan", width=50)
    usage_table.add_column("Description", style="white", width=40)

    usage_table.add_row(
        "fireship-gen generate tutorial.md",
        "Basic video generation"
    )
    usage_table.add_row(
        "fireship-gen generate tutorial.md -o awesome_video.mp4",
        "Custom output filename"
    )
    usage_table.add_row(
        "fireship-gen generate tutorial.md --preview",
        "Preview analysis only"
    )
    usage_table.add_row(
        "fireship-gen generate tutorial.md -r 4k --fps 120",
        "4K resolution, 120 FPS"
    )
    usage_table.add_row(
        "fireship-gen generate tutorial.md --no-memes",
        "Disable meme generation"
    )
    usage_table.add_row(
        "fireship-gen generate tutorial.md -m music.mp3",
        "Add background music"
    )

    console.print(usage_table)


@app.command()
def version():
    """
    📋 Show version information
    """

    from .. import __version__

    version_panel = Panel(
        f"[bold cyan]AI Fireship Video Generator[/bold cyan]\n\n"
        f"🚀 Version: [green]{__version__}[/green]\n"
        f"🤖 AI Models: [yellow]gpt-5, ElevenLabs, DALL-E 3[/yellow]\n"
        f"🎬 Video Engine: [blue]MoviePy + OpenCV[/blue]\n"
        f"⚡ Modern Python: [magenta]3.12+[/magenta]",
        title="[bold blue]VERSION INFO[/bold blue]",
        border_style="blue"
    )

    console.print(version_panel)


def _display_welcome():
    """Display welcome message"""

    welcome_text = Text()
    welcome_text.append("🚀 ", style="bold red")
    welcome_text.append("AI FIRESHIP GENERATOR", style="bold cyan")
    welcome_text.append(" 🔥\n", style="bold red")
    welcome_text.append("Powered by the latest AI models", style="dim blue")

    welcome_panel = Panel(
        welcome_text,
        subtitle="[dim]markdown → viral video[/dim]",
        border_style="bright_blue",
        padding=(0, 2)
    )

    console.print(welcome_panel)


def _display_completion(output_path: str):
    """Display completion message"""

    file_size = Path(output_path).stat().st_size / (1024 * 1024)  # MB

    completion_panel = Panel(
        f"🎉 [bold green]Video Generation Complete![/bold green]\n\n"
        f"📁 File: [cyan]{output_path}[/cyan]\n"
        f"📊 Size: [yellow]{file_size:.1f} MB[/yellow]\n\n"
        f"🔥 Your Fireship-style video is ready to upload!\n"
        f"🚀 Time to go viral! 📈",
        title="[bold green]SUCCESS[/bold green]",
        border_style="green",
        padding=(1, 2)
    )

    console.print(completion_panel)


def _show_example(title: str, content: str, filename: str):
    """Show an example markdown file"""

    example_panel = Panel(
        content,
        title=f"[bold cyan]{title}[/bold cyan] ({filename})",
        border_style="cyan",
        padding=(1, 2)
    )

    console.print(example_panel)
    console.print()


def main():
    """Main CLI entry point"""
    app()


if __name__ == "__main__":
    main()

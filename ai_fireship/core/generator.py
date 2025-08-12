"""
Main Video Generator - orchestrates the entire pipeline
"""

import asyncio
import os
from typing import Optional, Dict, Any
from pathlib import Path
import tempfile
import time

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.live import Live
from rich.layout import Layout
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from dotenv import load_dotenv

from .ai_analyzer import ContentAnalyzer, Scene, SceneType
from .voice_engine import VoiceEngine
from .visual_engine import VisualEngine
from .video_composer import VideoComposer
from .cache_manager import AssetCacheManager

# Load environment variables (including .env.local)
load_dotenv()
load_dotenv('.env.local')

console = Console()


class VideoGenerator:
    """Main orchestrator for AI-powered video generation"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._load_default_config()
        self.setup_components()

    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration from environment"""
        return {
            # API Keys
            "openai_api_key": os.getenv("OPENAI_API_KEY"),
            "elevenlabs_api_key": os.getenv("ELEVENLABS_API_KEY"),

            # Models
            "openai_model": os.getenv("OPENAI_MODEL", "gpt-5"),
            "elevenlabs_voice_id": os.getenv("ELEVENLABS_VOICE_ID", "UgBBYS2sOqTuMpoF3BR0"),

            # Video Settings
            "video_width": int(os.getenv("VIDEO_WIDTH", "1920")),
            "video_height": int(os.getenv("VIDEO_HEIGHT", "1080")),
            "video_fps": int(os.getenv("VIDEO_FPS", "60")),
            "video_quality": os.getenv("VIDEO_QUALITY", "high"),
            "target_total_seconds": int(os.getenv("TARGET_TOTAL_SECONDS", "0")) or None,
            # Simple meme mode (bypass scene analysis)
            "simple_meme_mode": os.getenv("SIMPLE_MEME_MODE", "true").lower() == "true",
            "memes_count": int(os.getenv("MEMES_COUNT", "20")),
            "meme_duration_seconds": float(os.getenv("MEME_DURATION_SECONDS", "12")),

            # AI Behavior
            "enable_meme_generation": os.getenv("ENABLE_MEME_GENERATION", "true").lower() == "true",
            "enable_dynamic_pacing": os.getenv("ENABLE_DYNAMIC_PACING", "true").lower() == "true",
            "enable_ai_voice_selection": os.getenv("ENABLE_AI_VOICE_SELECTION", "true").lower() == "true",
            "meme_frequency": float(os.getenv("MEME_FREQUENCY", "0.3")),

            # Advanced Features
            "use_ai_scene_analysis": os.getenv("USE_AI_SCENE_ANALYSIS", "true").lower() == "true",
            "enable_background_music": os.getenv("ENABLE_BACKGROUND_MUSIC", "true").lower() == "true",
            "use_advanced_transitions": os.getenv("USE_ADVANCED_TRANSITIONS", "true").lower() == "true",
        }

    def setup_components(self):
        """Initialize all AI components"""

        # Validate required API keys
        if not self.config["openai_api_key"]:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY environment variable.")

        if not self.config["elevenlabs_api_key"]:
            raise ValueError(
                "ElevenLabs API key is required. Set ELEVENLABS_API_KEY environment variable.")

        # Initialize cache manager
        self.cache_manager = AssetCacheManager()

        # Initialize components
        self.content_analyzer = ContentAnalyzer(
            api_key=self.config["openai_api_key"],
            model=self.config["openai_model"]
        )

        self.voice_engine = VoiceEngine(
            api_key=self.config["elevenlabs_api_key"] or "",
            default_voice="energetic"
        )

        self.visual_engine = VisualEngine(
            openai_api_key=self.config["openai_api_key"]
        )

        self.video_composer = VideoComposer(
            output_resolution=(
                self.config["video_width"], self.config["video_height"]),
            fps=self.config["video_fps"]
        )

    async def generate_video(
        self,
        markdown_path: str,
        output_path: str = None,
        background_music_path: Optional[str] = None
    ) -> str:
        """Generate complete video from markdown file"""

        # Set default output path with timestamp in current directory
        if output_path is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"fireship_video_{timestamp}.mp4"

        start_time = time.time()

        # Display startup banner
        self._display_startup_banner()

        try:
            # Read markdown content
            with open(markdown_path, 'r', encoding='utf-8') as f:
                markdown_content = f.read()

            console.print(
                f"\n📄 Loaded markdown: [cyan]{Path(markdown_path).name}[/cyan]")
            console.print(
                f"📝 Content length: {len(markdown_content)} characters")

            # Create session ID for caching (based on content hash and config)
            import hashlib
            config_str = f"{self.config.get('memes_count', 20)}_{self.config.get('meme_duration_seconds', 12)}"
            session_id = hashlib.md5(
                f"{markdown_content}_{config_str}".encode()).hexdigest()[:12]

            # Cache session metadata
            session_data = {
                "markdown_path": markdown_path,
                "output_path": output_path,
                "content_length": len(markdown_content),
                "config": {k: v for k, v in self.config.items() if k not in ['openai_api_key', 'elevenlabs_api_key']},
                "started_at": time.time()
            }
            self.cache_manager.cache_session_metadata(session_id, session_data)
            console.print(
                f"[dim blue]📝 Session cached: {session_id}[/dim blue]")

            # Clean up old cache entries proactively
            self.cache_manager.cleanup_old_cache()

            # Create main layout for live updates
            layout = Layout()
            layout.split_row(
                Layout(name="left", ratio=2),
                Layout(name="right", ratio=1)
            )

            # Simple mode: full voiceover + memes, skip AI scene analysis
            if self.config.get("simple_meme_mode"):
                console.print("\n" + "="*60)
                console.print(
                    "🧠 [bold blue]SIMPLE MODE: FULL VOICEOVER + MEMES[/bold blue]")
                console.print("="*60)

                memes_count = int(self.config.get(
                    "memes_count", 30))  # More memes
                meme_sec = float(self.config.get(
                    "meme_duration_seconds", 5.0))  # Shorter for faster pacing
                # We'll calculate actual total_hint after generating audio
                total_hint = memes_count * meme_sec  # Temporary hint

                synthetic_scene = Scene(
                    content=markdown_content,
                    scene_type=SceneType.EXPLANATION,
                    keywords=[],
                    emotional_tone="excited",
                    visual_style="meme_heavy",
                    duration_hint=total_hint,
                    meme_opportunity=0.9,
                    voice_emphasis=[],
                    transition_style="cut",
                )

                console.print("\n" + "="*60)
                console.print(
                    "🎙️ [bold green]VOICEOVER (FULL TEXT)[/bold green]")
                console.print("="*60)
                # Generate or reuse cached voiceover
                full_audio = await self.voice_engine.generate_scene_audio(
                    synthetic_scene,
                    "full_voiceover.mp3",
                    scene_index=0,
                    require_cache=False  # Allow generation if not cached
                )

                # Get actual audio duration and adjust meme timing
                try:
                    from moviepy.editor import AudioFileClip
                    audio_clip = AudioFileClip(full_audio)
                    actual_audio_duration = audio_clip.duration
                    audio_clip.close()

                    # Ensure memes cover the full audio duration - calculate required meme count
                    from math import ceil
                    target_meme_duration = float(
                        self.config.get("meme_duration_seconds", 7.0))
                    required_memes = ceil(
                        actual_audio_duration / target_meme_duration)

                    # Use the larger of requested count or required count to prevent gaps
                    memes_count = max(memes_count, required_memes)
                    meme_sec = actual_audio_duration / memes_count  # Exact coverage

                    console.print(
                        f"📊 Audio: {actual_audio_duration:.1f}s, Memes: {memes_count}, Duration: {meme_sec:.1f}s each")
                    console.print(
                        f"🎯 Full coverage: {memes_count * meme_sec:.1f}s (no black screen)")
                except Exception as e:
                    console.print(
                        f"[yellow]Could not get audio duration, using default: {e}[/yellow]")
                    meme_sec = 8.0  # Faster default

                console.print("\n" + "="*60)
                console.print(
                    "🎨 [bold magenta]GENERATING MEMES[/bold magenta]")
                console.print("="*60)
                meme_visuals = await self.visual_engine.generate_memes_for_text(
                    markdown_content, count=memes_count, duration_each=meme_sec
                )

                console.print("\n" + "="*60)
                console.print("🎬 [bold red]COMPOSING VIDEO[/bold red]")
                console.print("="*60)
                final_video_path = await self.video_composer.compose_memes_with_voiceover(
                    visuals=meme_visuals,
                    audio_path=full_audio,
                    output_path=output_path,
                )

                # Success summary
                end_time = time.time()
                total_time = end_time - start_time
                if final_video_path and Path(final_video_path).exists():
                    self._display_success_summary(final_video_path, total_time, [
                                                  synthetic_scene], len(meme_visuals))
                else:
                    console.print(
                        "[yellow]⚠️  Video file was not created successfully[/yellow]")
                    if not final_video_path:
                        final_video_path = output_path
                return final_video_path

            # Stage 1: AI Content Analysis
            console.print("\n" + "="*60)
            console.print(
                "🧠 [bold blue]STAGE 1: AI CONTENT ANALYSIS[/bold blue]")
            console.print("="*60)

            scenes = await self.content_analyzer.analyze_content(markdown_content)

            # Optionally scale scene duration hints to hit target duration
            target_seconds = self.config.get("target_total_seconds")
            if target_seconds:
                current = sum(max(1.0, s.duration_hint) for s in scenes)
                if current > 0:
                    scale = max(0.1, float(target_seconds) / float(current))
                    for s in scenes:
                        s.duration_hint = max(
                            1.0, float(s.duration_hint) * scale)

            self._display_scenes_summary(scenes)

            # Stage 2: Voice Generation
            console.print("\n" + "="*60)
            console.print(
                "🎙️ [bold green]STAGE 2: VOICE GENERATION[/bold green]")
            console.print("="*60)

            audio_files = await self.voice_engine.generate_voiceovers(scenes)

            console.print(f"✅ Generated {len(audio_files)} voice clips")

            # Stage 3: Visual Generation
            console.print("\n" + "="*60)
            console.print(
                "🎨 [bold magenta]STAGE 3: VISUAL GENERATION[/bold magenta]")
            console.print("="*60)

            scene_visuals = await self.visual_engine.generate_scene_visuals(scenes)

            total_visuals = sum(len(visuals) for visuals in scene_visuals)
            console.print(f"✅ Generated {total_visuals} visual assets")

            # Stage 4: Video Composition
            console.print("\n" + "="*60)
            console.print("🎬 [bold red]STAGE 4: VIDEO COMPOSITION[/bold red]")
            console.print("="*60)

            final_video_path = await self.video_composer.compose_video(
                scenes=scenes,
                audio_files=audio_files,
                scene_visuals=scene_visuals,
                output_path=output_path,
                background_music=background_music_path
            )

            # Success summary
            end_time = time.time()
            total_time = end_time - start_time

            # Check if video was actually created
            if final_video_path and Path(final_video_path).exists():
                self._display_success_summary(
                    final_video_path, total_time, scenes, total_visuals)
            else:
                console.print(
                    "[yellow]⚠️  Video file was not created successfully[/yellow]")
                if not final_video_path:
                    final_video_path = output_path  # Use intended path anyway

            return final_video_path

        except Exception as e:
            console.print(f"\n[bold red]❌ Generation failed: {e}[/bold red]")
            console.print_exception()
            raise

        finally:
            # Cleanup temporary files
            self._cleanup_components()

    def _display_startup_banner(self):
        """Display startup banner"""
        banner_text = Text()
        banner_text.append(
            "🚀 AI FIRESHIP VIDEO GENERATOR 🚀\n", style="bold red")
        banner_text.append(
            "Powered by gpt-5, ElevenLabs & DALL-E 3", style="bold blue")

        banner = Panel(
            banner_text,
            title="[bold cyan]LATEST AI TECH[/bold cyan]",
            subtitle="[dim]Convert markdown → viral videos[/dim]",
            border_style="bright_blue",
            padding=(1, 2)
        )

        console.print(banner)

    def _display_scenes_summary(self, scenes):
        """Display analyzed scenes summary"""

        table = Table(title="📊 Scene Analysis Results", show_header=True)
        table.add_column("Scene", style="cyan", width=8)
        table.add_column("Type", style="green", width=12)
        table.add_column("Tone", style="yellow", width=10)
        table.add_column("Duration", style="magenta", width=8)
        table.add_column("Meme Score", style="red", width=10)
        table.add_column("Content Preview", style="white", width=30)

        total_duration = 0

        for i, scene in enumerate(scenes):
            table.add_row(
                f"#{i+1}",
                scene.scene_type.value.title(),
                scene.emotional_tone.title(),
                f"{scene.duration_hint:.1f}s",
                f"{scene.meme_opportunity:.1%}",
                scene.content[:30] +
                "..." if len(scene.content) > 30 else scene.content
            )
            total_duration += scene.duration_hint

        console.print(table)
        console.print(
            f"\n📊 Total estimated duration: [bold]{total_duration:.1f} seconds[/bold]")
        console.print(
            f"🎯 Scenes with high meme potential: {sum(1 for s in scenes if s.meme_opportunity > 0.5)}")

    def _display_success_summary(self, output_path: str, duration: float, scenes, visual_count: int):
        """Display success summary"""

        try:
            file_size = Path(output_path).stat().st_size / (1024 * 1024)  # MB
        except (OSError, FileNotFoundError):
            file_size = 0.0  # File doesn't exist or can't be read

        summary = Table(title="✅ Generation Complete!", show_header=True)
        summary.add_column("Metric", style="cyan")
        summary.add_column("Value", style="green")

        summary.add_row("Output File", output_path)
        summary.add_row("File Size", f"{file_size:.1f} MB")
        summary.add_row("Processing Time", f"{duration:.1f} seconds")
        summary.add_row("Scenes Generated", str(len(scenes)))
        summary.add_row("Visual Assets", str(visual_count))
        summary.add_row("Total Duration",
                        f"{sum(s.duration_hint for s in scenes):.1f}s")

        console.print(summary)

        # Final message
        success_panel = Panel(
            f"🎉 [bold green]Your Fireship-style video is ready![/bold green]\n\n"
            f"📁 Location: [cyan]{output_path}[/cyan]\n"
            f"⏱️  Duration: {sum(s.duration_hint for s in scenes):.1f} seconds\n"
            f"🚀 Ready to go viral! 🔥",
            title="[bold green]SUCCESS[/bold green]",
            border_style="green",
            padding=(1, 2)
        )

        console.print(success_panel)

    def _cleanup_components(self):
        """Clean up all temporary files"""
        try:
            self.voice_engine.cleanup()
            self.visual_engine.cleanup()
            self.video_composer.cleanup()
        except Exception as e:
            console.print(f"[yellow]Warning during cleanup: {e}[/yellow]")

    async def generate_preview(self, markdown_path: str) -> Dict[str, Any]:
        """Generate preview analysis without creating video"""

        with open(markdown_path, 'r', encoding='utf-8') as f:
            markdown_content = f.read()

        console.print(
            "🔍 [bold blue]Analyzing content for preview...[/bold blue]")

        scenes = await self.content_analyzer.analyze_content(markdown_content)

        # Calculate estimates
        total_duration = sum(s.duration_hint for s in scenes)
        meme_count = sum(1 for s in scenes if s.meme_opportunity > 0.5)

        # Debug meme opportunities
        for i, s in enumerate(scenes):
            console.print(
                f"[dim]Scene {i+1}: {s.meme_opportunity:.2f} meme score[/dim]")

        preview_data = {
            "scenes": len(scenes),
            "estimated_duration": total_duration,
            "meme_opportunities": meme_count,
            "dominant_tone": max(set(s.emotional_tone for s in scenes),
                                 key=[s.emotional_tone for s in scenes].count),
            "scene_breakdown": [
                {
                    "type": s.scene_type.value,
                    "tone": s.emotional_tone,
                    "duration": s.duration_hint,
                    "keywords": s.keywords[:3],
                    "meme_score": s.meme_opportunity
                }
                for s in scenes
            ]
        }

        self._display_preview(preview_data)

        return preview_data

    def _display_preview(self, preview_data: Dict[str, Any]):
        """Display preview analysis"""

        preview_panel = Panel(
            f"📊 [bold cyan]Content Preview[/bold cyan]\n\n"
            f"🎬 Scenes: {preview_data['scenes']}\n"
            f"⏱️  Duration: ~{preview_data['estimated_duration']:.1f} seconds\n"
            f"😂 Meme opportunities: {preview_data['meme_opportunities']}\n"
            f"🎭 Dominant tone: {preview_data['dominant_tone'].title()}\n\n"
            f"💡 This content looks great for a Fireship-style video!",
            title="[bold blue]PREVIEW ANALYSIS[/bold blue]",
            border_style="blue"
        )

        console.print(preview_panel)

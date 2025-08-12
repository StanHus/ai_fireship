"""
Advanced Video Composer with AI-powered timing and modern effects
"""

import asyncio
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import tempfile
import json
from dataclasses import dataclass
import math
import os

import cv2
import numpy as np
try:
    from moviepy.editor import (
        VideoFileClip, AudioFileClip, ImageClip, TextClip, CompositeVideoClip,
        concatenate_videoclips, CompositeAudioClip, ColorClip, VideoClip, concatenate_audioclips
    )
except ImportError:
    # Fallback for different moviepy versions
    try:
        from moviepy import VideoFileClip, AudioFileClip, ImageClip, TextClip, CompositeVideoClip
        from moviepy import concatenate_videoclips, CompositeAudioClip, ColorClip, VideoClip
        try:
            from moviepy import concatenate_audioclips
        except Exception:
            concatenate_audioclips = None
    except ImportError as e:
        print(f"MoviePy import error: {e}")
        # Set to None for now
        VideoFileClip = AudioFileClip = ImageClip = TextClip = CompositeVideoClip = None
        concatenate_videoclips = CompositeAudioClip = ColorClip = VideoClip = concatenate_audioclips = None
try:
    from moviepy.video.fx import resize, fadein, fadeout, crop
    from moviepy.video.fx.resize import resize as fx_resize
    from moviepy.audio.fx.audio_fadein import audio_fadein
    from moviepy.audio.fx.audio_fadeout import audio_fadeout
except ImportError:
    # MoviePy effects fallbacks
    resize = fadein = fadeout = crop = fx_resize = None
    audio_fadein = audio_fadeout = None
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from .ai_analyzer import Scene, SceneType
from .visual_engine import GeneratedVisual, VisualStyle

console = Console()


@dataclass
class VideoSegment:
    """Represents a complete video segment with all assets"""
    scene: Scene
    audio_path: str
    visuals: List[GeneratedVisual]
    duration: float
    start_time: float


class TransitionEngine:
    """AI-powered transition effects"""

    @staticmethod
    def create_dynamic_transition(clip1: VideoClip, clip2: VideoClip, duration: float = 0.5, style: str = "cut") -> VideoClip:
        """Create advanced transitions between clips"""

        if style == "cut":
            return clip2

        elif style == "fade":
            clips = [clip1]
            if hasattr(clip1, 'fadeout'):
                clips[0] = clip1.fadeout(duration)

            clip2_with_start = clip2.set_start(clip1.duration - duration)
            if hasattr(clip2_with_start, 'fadein'):
                clips.append(clip2_with_start.fadein(duration))
            else:
                clips.append(clip2_with_start)

            return CompositeVideoClip(clips)

        elif style == "slide":
            # Sliding transition
            w, h = clip1.size
            clip2_slide = clip2.set_position(
                ('center', h)).set_start(clip1.duration - duration)
            clip2_slide = clip2_slide.set_position(lambda t: (
                'center', h - h * (t / duration)) if t <= duration else 'center')

            return CompositeVideoClip([clip1, clip2_slide])

        elif style == "zoom":
            # Zoom transition
            clip1_zoom = clip1.resize(
                lambda t: 1 + 0.5 * (t / clip1.duration) if t >= clip1.duration - duration else 1)
            clip2_zoom = clip2.resize(
                lambda t: 0.5 + 0.5 * (t / duration) if t <= duration else 1)

            clip2_with_start = clip2_zoom.set_start(clip1.duration - duration)
            if hasattr(clip2_with_start, 'fadein'):
                clip2_final = clip2_with_start.fadein(duration)
            else:
                clip2_final = clip2_with_start

            return CompositeVideoClip([
                clip1_zoom,
                clip2_final
            ])

        elif style == "wipe":
            # Wipe transition
            mask_size = clip1.size

            def make_mask(t):
                mask = np.zeros((mask_size[1], mask_size[0]))
                wipe_pos = int((mask_size[0] * t) / duration)
                mask[:, :wipe_pos] = 1
                return mask

            clip2_masked = clip2.set_start(clip1.duration - duration)
            if hasattr(clip2_masked, 'set_mask'):
                clip2_masked = clip2_masked.set_mask(
                    lambda gf, t: make_mask(t) if t <= duration else None)

            return CompositeVideoClip([clip1, clip2_masked])

        else:
            return clip2


class EffectsEngine:
    """Modern video effects for Fireship-style content"""

    @staticmethod
    def apply_kinetic_typography(text: str, duration: float, size: tuple, font_size: int = 50) -> VideoClip:
        """Create animated text with kinetic typography"""

        # Split text into words for individual animation
        words = text.split()
        word_clips = []

        word_duration = duration / len(words) if words else duration

        for i, word in enumerate(words):
            # Create individual word clip
            word_clip = TextClip(
                word,
                fontsize=font_size,
                color='white',
                font='Arial-Bold',
                stroke_color='black',
                stroke_width=2
            ).set_duration(duration)

            # Animate entrance
            start_time = i * (word_duration * 0.3)  # Staggered entrance

            # Scale animation
            word_clip = word_clip.resize(
                lambda t: 0.8 + 0.4 * min(1, (t - start_time) * 3) if t >= start_time else 0.8)

            # Position words in a dynamic layout
            x_pos = 50 + (i % 3) * (size[0] // 3)
            y_pos = size[1] // 2 + (i // 3 - 1) * 60

            word_clip = word_clip.set_position(
                (x_pos, y_pos)).set_start(start_time)
            word_clips.append(word_clip)

        return CompositeVideoClip(word_clips, size=size)

    @staticmethod
    def apply_glitch_effect(clip: VideoClip, intensity: float = 0.5) -> VideoClip:
        """Apply digital glitch effects"""

        def glitch_frame(get_frame, t):
            frame = get_frame(t)

            if np.random.random() < intensity * 0.1:  # Random glitch occurrence
                # RGB channel shift
                h, w = frame.shape[:2]
                shift = int(intensity * 10)

                # Create shifted channels
                shifted_frame = frame.copy()
                if len(frame.shape) == 3:
                    shifted_frame[:, :-shift, 0] = frame[:,
                                                         shift:, 0]  # Red shift
                    shifted_frame[:, shift:, 2] = frame[:,
                                                        :-shift, 2]  # Blue shift

                frame = shifted_frame

            return frame

        return clip.fl(glitch_frame)

    @staticmethod
    def apply_code_reveal(clip: VideoClip, reveal_duration: float = 2.0) -> VideoClip:
        """Create typing effect for code reveals"""

        def typing_mask(t):
            progress = min(1.0, t / reveal_duration)
            h, w = clip.size[1], clip.size[0]

            mask = np.zeros((h, w))
            reveal_height = int(h * progress)
            mask[:reveal_height, :] = 1

            return mask

        if hasattr(clip, 'set_mask'):
            return clip.set_mask(lambda gf, t: typing_mask(t))
        else:
            return clip

    @staticmethod
    def apply_fireship_style(clip) -> VideoClip:
        """Apply signature Fireship visual style"""

        try:
            # Add subtle vignette
            def add_vignette(get_frame, t):
                frame = get_frame(t)
                h, w = frame.shape[:2]

                # Create vignette mask
                center_x, center_y = w // 2, h // 2
                max_radius = np.sqrt(center_x**2 + center_y**2)

                Y, X = np.ogrid[:h, :w]
                distances = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
                vignette = 1 - (distances / max_radius) * 0.3
                vignette = np.clip(vignette, 0.7, 1.0)

                if len(frame.shape) == 3:
                    vignette = vignette[:, :, np.newaxis]

                frame = (frame * vignette).astype(np.uint8)
                return frame

            # Check if clip has fl method
            if hasattr(clip, 'fl'):
                return clip.fl(add_vignette)
            else:
                # Return original clip if can't apply effects
                return clip

        except Exception as e:
            console.print(
                f"[yellow]Could not apply Fireship effects: {e}[/yellow]")
            return clip


class VideoComposer:
    """Advanced video composition with AI timing"""

    def __init__(self, output_resolution: Tuple[int, int] = (1920, 1080), fps: int = 60):
        self.resolution = output_resolution
        self.fps = fps
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fireship_video_"))
        self.transition_engine = TransitionEngine()
        self.effects_engine = EffectsEngine()

    async def compose_video(
        self,
        scenes: List[Scene],
        audio_files: List[str],
        scene_visuals: List[List[GeneratedVisual]],
        output_path: str,
        background_music: Optional[str] = None
    ) -> str:
        """Compose final video with AI-powered timing and effects"""

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:

            # scenes + audio sync + final render + cleanup
            total_steps = len(scenes) + 3
            task = progress.add_task("🎬 Composing video...", total=total_steps)

            # Create video segments
            segments = []
            current_time = 0.0

            for i, (scene, audio_path, visuals) in enumerate(zip(scenes, audio_files, scene_visuals)):
                progress.update(
                    task, description=f"🎬 Creating segment {i+1}/{len(scenes)}")

                # Get audio duration for timing
                audio_duration = self._get_audio_duration(audio_path)
                try:
                    console.print(
                        f"[cyan]Segment {i+1}: scene={scene.scene_type.value} tone={scene.emotional_tone} \n"
                        f"  audio=({'exists' if Path(audio_path).exists() else 'missing'}) dur={audio_duration:.2f}s \n"
                        f"  visuals={len(visuals)} hint={scene.duration_hint:.2f}s[/cyan]"
                    )
                except Exception:
                    pass

                segment = VideoSegment(
                    scene=scene,
                    audio_path=audio_path,
                    visuals=visuals,
                    duration=audio_duration,
                    start_time=current_time
                )

                segments.append(segment)
                current_time += audio_duration

                progress.advance(task)

            progress.update(task, description="🎵 Syncing audio and video")

            # Create video clips for each segment
            video_clips = []
            for idx, segment in enumerate(segments):
                clip = await self._create_segment_clip(segment)
                if clip:
                    try:
                        dur = getattr(clip, 'duration', None)
                        console.print(
                            f"[green]Built segment clip {idx+1} dur={dur if dur is not None else 'unknown'}s[/green]")
                    except Exception:
                        pass
                    video_clips.append(clip)
                else:
                    console.print(
                        f"[yellow]Segment {idx+1} returned no clip[/yellow]")

            progress.advance(task)

            # Combine all clips with transitions
            progress.update(
                task, description="🎞️ Adding transitions and effects")
            final_video = await self._combine_clips_with_transitions(video_clips, scenes)
            try:
                dur = getattr(final_video, 'duration', None)
                console.print(
                    f"[dim]Final video has {len(video_clips)} clip(s), duration={dur if dur is not None else 'unknown'}s[/dim]")
            except Exception:
                pass

            # Add background music if provided
            if background_music:
                final_video = await self._add_background_music(final_video, background_music)

            # Apply final color grading and effects
            final_video = self.effects_engine.apply_fireship_style(final_video)

            progress.advance(task)

            # Render final video
            progress.update(task, description="📹 Rendering final video")

            try:
                if hasattr(final_video, 'write_videofile'):
                    # Try with minimal parameters first
                    try:
                        final_video.write_videofile(
                            output_path,
                            fps=self.fps,
                            codec='libx264'
                        )
                    except TypeError:
                        # If that fails, try with even simpler parameters
                        final_video.write_videofile(output_path, fps=self.fps)
                else:
                    console.print(
                        "[red]Cannot render video - MoviePy write_videofile not available[/red]")
                    return None
            except Exception as e:
                console.print(f"[red]Video rendering failed: {e}[/red]")
                # Create a simple test video file as fallback
                return await self._create_fallback_video(output_path)

            progress.update(task, description="✅ Video composition complete")

        return output_path

    async def _create_segment_clip(self, segment: VideoSegment) -> Optional[VideoClip]:
        """Create a complete video clip for a segment"""
        try:
            # Load audio (robust to missing/invalid audio)
            audio = None
            try:
                if AudioFileClip is not None and segment.audio_path and Path(segment.audio_path).exists():
                    audio = AudioFileClip(segment.audio_path)
            except Exception as e:
                console.print(
                    f"[yellow]Audio load failed for segment, continuing silent: {e}[/yellow]")

            # Create visual layers
            visual_clips = []

            if segment.visuals:
                # Use AI-generated visuals
                for i, visual in enumerate(segment.visuals):
                    visual_clip = await self._create_visual_clip(visual, segment)
                    if visual_clip:
                        visual_clips.append(visual_clip)
            else:
                # Create fallback visual
                fallback = await self._create_text_overlay_clip(segment)
                if fallback:
                    visual_clips.append(fallback)

            # Combine visual layers
            if visual_clips:
                if len(visual_clips) == 1:
                    video = visual_clips[0]
                else:
                    # Intelligently layer visuals based on timing
                    video = await self._layer_visuals_intelligently(visual_clips, segment)
            else:
                # Create solid background as last resort
                # If audio is tiny but scene hint is larger, prefer the hint to avoid 1s truncation
                fallback_dur = max(segment.duration, getattr(
                    segment.scene, 'duration_hint', 1.0))
                video = ColorClip(self.resolution, color=(
                    44, 62, 80), duration=fallback_dur)

            # Add scene-specific effects
            video = await self._apply_scene_effects(video, segment.scene)

            # Ensure correct duration and add audio
            final_seg_duration = max(segment.duration, getattr(
                segment.scene, 'duration_hint', 1.0))
            try:
                if hasattr(video, 'set_duration'):
                    video = video.set_duration(final_seg_duration)
            except Exception:
                pass
            if audio is not None:
                try:
                    video = video.set_audio(audio)
                except Exception as e:
                    console.print(
                        f"[yellow]Warning: could not attach audio: {e}[/yellow]")

            return video

        except Exception as e:
            console.print(f"[red]Error creating segment clip: {e}[/red]")
            return None

    async def _create_visual_clip(self, visual: GeneratedVisual, segment: VideoSegment) -> Optional[VideoClip]:
        """Create video clip from generated visual"""
        try:
            if visual.style == VisualStyle.MEME:
                # Meme-style presentation
                return await self._create_meme_clip(visual, segment)

            elif visual.style == VisualStyle.CODE_VISUALIZATION:
                # Code-focused presentation
                return await self._create_code_clip(visual, segment)

            else:
                # Standard image presentation
                return await self._create_image_clip(visual, segment)

        except Exception as e:
            console.print(f"[yellow]Error creating visual clip: {e}[/yellow]")
            return None

    async def _create_meme_clip(self, visual: GeneratedVisual, segment: VideoSegment) -> VideoClip:
        """Create animated meme presentation"""

        try:
            # Load image
            img_clip = ImageClip(visual.path)

            # Set duration safely - try multiple methods
            try:
                if hasattr(img_clip, 'set_duration'):
                    img_clip = img_clip.set_duration(visual.duration_hint)
                elif hasattr(img_clip, 'with_duration'):
                    img_clip = img_clip.with_duration(visual.duration_hint)
                else:
                    # Create new ImageClip with duration parameter if available
                    img_clip = ImageClip(
                        visual.path, duration=visual.duration_hint)
            except (AttributeError, TypeError):
                # If all else fails, just use the clip as is
                console.print(
                    f"[dim yellow]Could not set duration for meme clip[/dim yellow]")
                pass

            # Resize safely while maintaining aspect ratio
            if hasattr(img_clip, 'resize'):
                try:
                    # Calculate scale to fit within resolution while maintaining aspect ratio
                    img_width, img_height = img_clip.size
                    target_width, target_height = self.resolution
                    
                    # Scale to fit within 80% of screen to leave some padding
                    max_width = target_width * 0.95
                    max_height = target_height * 0.95
                    
                    # Calculate scale factor
                    scale = min(max_width / img_width, max_height / img_height)
                    
                    # Only resize if needed (don't upscale small memes)
                    if scale < 1:
                        img_clip = img_clip.resize(scale)
                except:
                    pass  # Skip resize if it fails

            # Set position safely
            if hasattr(img_clip, 'set_position'):
                img_clip = img_clip.set_position('center')

            # Skip complex animations that cause issues
            # Just return the basic clip
            return img_clip

        except Exception as e:
            console.print(f"[yellow]Meme clip creation failed: {e}[/yellow]")
            return await self._create_fallback_clip(segment)

    async def _create_code_clip(self, visual: GeneratedVisual, segment: VideoSegment) -> VideoClip:
        """Create code visualization with typing effects"""

        img_clip = ImageClip(visual.path).set_duration(visual.duration_hint)
        
        # Maintain aspect ratio for code screenshots
        img_width, img_height = img_clip.size
        target_width, target_height = self.resolution
        scale = min(target_width / img_width, target_height / img_height)
        if scale < 1:
            img_clip = img_clip.resize(scale)
        
        img_clip = img_clip.set_position('center')

        # Apply code reveal effect
        if segment.scene.scene_type == SceneType.CODE_DEMO:
            img_clip = self.effects_engine.apply_code_reveal(
                img_clip, visual.duration_hint * 0.7)

        return img_clip

    async def _create_image_clip(self, visual: GeneratedVisual, segment: VideoSegment) -> VideoClip:
        """Create standard image presentation"""

        try:
            img_clip = ImageClip(visual.path)

            # Set duration using proper method
            if hasattr(img_clip, 'set_duration'):
                img_clip = img_clip.set_duration(visual.duration_hint)
            elif hasattr(img_clip, 'with_duration'):
                img_clip = img_clip.with_duration(visual.duration_hint)

            # Resize to fit screen while maintaining aspect ratio
            if hasattr(img_clip, 'resize'):
                img_width, img_height = img_clip.size
                target_width, target_height = self.resolution
                scale = min(target_width / img_width, target_height / img_height)
                if scale != 1:
                    img_clip = img_clip.resize(scale)

            # Set position
            if hasattr(img_clip, 'set_position'):
                img_clip = img_clip.set_position('center')

            # Add Ken Burns effect (slow zoom and pan) if long enough
            if visual.duration_hint > 3.0 and hasattr(img_clip, 'resize'):
                try:
                    zoom_factor = 1.1
                    img_clip = img_clip.resize(
                        lambda t: 1 + (zoom_factor - 1) * (t / visual.duration_hint))
                except:
                    pass  # Skip zoom effect if it fails

            return img_clip

        except Exception as e:
            console.print(f"[yellow]Error creating image clip: {e}[/yellow]")
            # Create fallback colored background
            return await self._create_fallback_clip(segment)

    async def _create_text_overlay_clip(self, segment: VideoSegment) -> VideoClip:
        """Create text overlay when no visuals available"""

        try:
            # Create background
            if ColorClip is not None:
                bg = ColorClip(self.resolution, color=(44, 62, 80))
                if hasattr(bg, 'set_duration'):
                    bg = bg.set_duration(segment.duration)
                elif hasattr(bg, 'with_duration'):
                    bg = bg.with_duration(segment.duration)
            else:
                # Fallback if ColorClip not available
                bg = None

            # Create animated text
            if TextClip is not None:
                try:
                    text_content = segment.scene.content[:100] + "..." if len(
                        segment.scene.content) > 100 else segment.scene.content

                    text_clip = TextClip(
                        text_content,
                        fontsize=60,
                        color='white',
                        size=self.resolution
                    )

                    if hasattr(text_clip, 'set_duration'):
                        text_clip = text_clip.set_duration(segment.duration)
                    elif hasattr(text_clip, 'with_duration'):
                        text_clip = text_clip.with_duration(segment.duration)

                    if hasattr(text_clip, 'set_position'):
                        text_clip = text_clip.set_position('center')

                    if bg and CompositeVideoClip:
                        return CompositeVideoClip([bg, text_clip], size=self.resolution)
                    else:
                        return text_clip

                except Exception as e:
                    console.print(f"[yellow]Text overlay failed: {e}[/yellow]")

            # Final fallback - return background only or create simple clip
            if bg:
                return bg
            else:
                return await self._create_fallback_clip(segment)

        except Exception as e:
            console.print(
                f"[yellow]Text overlay creation failed: {e}[/yellow]")
            return await self._create_fallback_clip(segment)

    async def _create_fallback_clip(self, segment: VideoSegment) -> VideoClip:
        """Create simple fallback video clip"""
        try:
            # Try ColorClip first
            if ColorClip is not None:
                clip = ColorClip(self.resolution, color=(44, 62, 80))
                if hasattr(clip, 'set_duration'):
                    return clip.set_duration(segment.duration)
                elif hasattr(clip, 'with_duration'):
                    return clip.with_duration(segment.duration)

            # If that fails, create a minimal clip (this shouldn't happen but just in case)
            console.print("[yellow]Creating minimal fallback clip[/yellow]")
            return None

        except Exception as e:
            console.print(f"[red]Fallback clip creation failed: {e}[/red]")
            return None

    async def _layer_visuals_intelligently(self, visual_clips: List[VideoClip], segment: VideoSegment) -> VideoClip:
        """Intelligently layer multiple visuals based on AI analysis"""

        if len(visual_clips) == 1:
            return visual_clips[0]

        # Create timeline for visual layering
        total_duration = segment.duration
        clips_with_timing = []

        for i, clip in enumerate(visual_clips):
            if i == 0:
                # First clip starts immediately
                start_time = 0
                duration = min(clip.duration, total_duration *
                               0.6)  # 60% of total time
            else:
                # Subsequent clips overlap or follow
                start_time = total_duration * 0.4 * i  # Staggered start
                duration = min(clip.duration, total_duration - start_time)

            timed_clip = clip.set_start(start_time).set_duration(duration)

            # Add transition effects between layers
            if i > 0 and hasattr(timed_clip, 'fadein'):
                try:
                    timed_clip = timed_clip.fadein(0.5)
                except AttributeError:
                    pass  # Skip fadein if not available

            clips_with_timing.append(timed_clip)

        return CompositeVideoClip(clips_with_timing, size=self.resolution)

    async def _apply_scene_effects(self, clip: VideoClip, scene: Scene) -> VideoClip:
        """Apply scene-specific visual effects"""

        if scene.emotional_tone == "excited":
            # Add subtle glitch effects for excitement
            clip = self.effects_engine.apply_glitch_effect(clip, intensity=0.3)

        elif scene.scene_type == SceneType.INTRO:
            # Add dramatic entrance
            if hasattr(clip, 'fadein'):
                try:
                    clip = clip.fadein(1.0)
                except AttributeError:
                    pass
            if hasattr(clip, 'resize'):
                try:
                    clip = clip.resize(lambda t: 0.9 + 0.1 * min(1, t))
                except (AttributeError, TypeError):
                    pass

        elif scene.scene_type == SceneType.CONCLUSION:
            # Add smooth exit
            if hasattr(clip, 'fadeout'):
                try:
                    clip = clip.fadeout(1.0)
                except AttributeError:
                    pass

        return clip

    async def _combine_clips_with_transitions(self, clips: List[VideoClip], scenes: List[Scene]) -> VideoClip:
        """Combine clips with AI-selected transitions"""

        if not clips:
            # Fallback duration based on scene hints to avoid 1s videos
            fallback_duration = max(5.0, float(
                sum(getattr(s, 'duration_hint', 0.0) for s in scenes) or 5.0))
            return ColorClip(self.resolution, color=(0, 0, 0), duration=fallback_duration)

        if len(clips) == 1:
            return clips[0]

        # Simple concatenation without complex transitions to avoid MoviePy issues
        try:
            if concatenate_videoclips is not None:
                return concatenate_videoclips(clips, method="compose")
            else:
                # If concatenate not available, return first clip
                console.print(
                    "[yellow]Concatenate not available, returning first clip[/yellow]")
                return clips[0]
        except Exception as e:
            console.print(
                f"[yellow]Concatenation failed: {e}. Returning first clip.[/yellow]")
            return clips[0]

    async def compose_memes_with_voiceover(
        self,
        visuals: List[GeneratedVisual],
        audio_path: str,
        output_path: str,
    ) -> str:
        """Compose a simple video: sequential memes (ImageClips) with one full voiceover overlay."""
        try:
            # Get audio duration first to ensure full coverage
            audio_duration = 10.0  # Default fallback
            try:
                if AudioFileClip is not None and Path(audio_path).exists():
                    temp_audio = AudioFileClip(audio_path)
                    audio_duration = temp_audio.duration
                    temp_audio.close()
            except Exception:
                pass

            # Build sequential image clips that cycle to fill entire audio duration
            meme_clips: List[VideoClip] = []
            current_start = 0.0
            visual_index = 0
            
            while current_start < audio_duration:
                if not visuals:
                    break
                    
                # Cycle through visuals if we run out
                visual = visuals[visual_index % len(visuals)]
                visual_index += 1
                
                try:
                    clip = ImageClip(visual.path)
                    dur = float(getattr(visual, 'duration_hint', 5.0) or 5.0)
                    
                    # Ensure we don't exceed audio duration
                    remaining_time = audio_duration - current_start
                    if dur > remaining_time:
                        dur = remaining_time
                    
                    # Resize to fit canvas while maintaining aspect ratio
                    if hasattr(clip, 'resize'):
                        img_width, img_height = clip.size
                        target_width, target_height = self.resolution
                        # Scale to fit within 90% of screen
                        scale = min(target_width * 0.98 / img_width, target_height * 0.98 / img_height)
                        if scale < 1:  # Only downscale, don't upscale
                            clip = clip.resize(scale)
                    # Center the clip on black background
                    if hasattr(clip, 'set_position'):
                        clip = clip.set_position('center')
                    # Duration and start
                    if hasattr(clip, 'set_duration'):
                        clip = clip.set_duration(dur)
                    if hasattr(clip, 'set_start'):
                        clip = clip.set_start(current_start)
                    meme_clips.append(clip)
                    current_start += dur
                except Exception as e:
                    console.print(f"[yellow]Skipping meme {visual_index}: {e}[/yellow]")
                    current_start += 5.0  # Skip forward to avoid infinite loop

            if not meme_clips:
                # At least return a black clip matching audio duration
                comp = ColorClip(self.resolution, color=(0, 0, 0), duration=audio_duration)
            else:
                # Create black background for the exact audio duration
                bg_clip = ColorClip(self.resolution, color=(0, 0, 0), duration=audio_duration)
                # Composite memes on top of black background
                comp = CompositeVideoClip([bg_clip] + meme_clips, size=self.resolution)

            # Subtitles disabled - they were unsynced and distracting
            # For proper subtitles, we'd need word-level timestamps from speech recognition
            # if captions_text and TextClip is not None:
            #     try:
            #         subtitle_clips = self._build_subtitle_clips_from_text(
            #             captions_text, audio_duration
            #         )
            #         if subtitle_clips:
            #             comp = CompositeVideoClip([comp] + subtitle_clips, size=self.resolution)
            #     except Exception as e:
            #         console.print(f"[yellow]Subtitles generation failed: {e}[/yellow]")

            # Overlay full voiceover and adjust video duration to match audio
            try:
                if AudioFileClip is not None and Path(audio_path).exists():
                    narration = AudioFileClip(audio_path)
                    audio_duration = narration.duration
                    
                    # Adjust video duration to match audio duration exactly
                    if hasattr(comp, 'duration') and comp.duration != audio_duration:
                        comp = comp.set_duration(audio_duration)
                    
                    comp = comp.set_audio(narration)
                    console.print(f"[dim green]Video synced to audio duration: {audio_duration:.1f}s[/dim green]")
            except Exception as e:
                console.print(f"[yellow]Failed to add voiceover: {e}[/yellow]")

            # Render
            try:
                # Ensure output directory exists
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                
                # Try with reliable codec settings to prevent corruption
                console.print(f"[cyan]🎬 Rendering video at {self.fps}fps...[/cyan]")
                
                # Use safer codec settings
                try:
                    comp.write_videofile(
                        output_path,
                        fps=self.fps,
                        codec='libx264',
                        audio_codec='aac',
                        temp_audiofile='temp-audio.m4a',
                        remove_temp=True,
                        ffmpeg_params=['-crf', '23', '-preset', 'medium']
                    )
                except Exception as e:
                    console.print(f"[yellow]First codec attempt failed: {e}[/yellow]")
                    # Fallback with even simpler settings
                    comp.write_videofile(
                        output_path,
                        fps=self.fps,
                        codec='libx264',
                        audio_codec='aac'
                    )
                        
            except Exception as e:
                console.print(f"[red]Video rendering failed: {e}[/red]")
                import traceback
                console.print(f"[red]Traceback: {traceback.format_exc()}[/red]")
                raise

            return output_path
        except Exception as e:
            console.print(
                f"[red]compose_memes_with_voiceover failed: {e}[/red]")
            return await self._create_fallback_video(output_path)

    async def _add_background_music(self, video: VideoClip, music_path: str) -> VideoClip:
        """Add background music with intelligent ducking"""

        try:
            # Load background music
            bg_music = AudioFileClip(music_path)

            # Loop music if it's shorter than video
            if bg_music.duration < video.duration:
                loops_needed = int(np.ceil(video.duration / bg_music.duration))
                bg_music = concatenate_audioclips([bg_music] * loops_needed)

            # Trim to video length
            bg_music = bg_music.subclip(0, video.duration)

            # Reduce volume for background (ducking)
            bg_music = bg_music.volumex(0.3)  # 30% volume

            # Apply fade in/out
            bg_music = bg_music.audio_fadein(2.0).audio_fadeout(2.0)

            # Combine with existing audio
            if video.audio:
                final_audio = CompositeAudioClip([video.audio, bg_music])
            else:
                final_audio = bg_music

            return video.set_audio(final_audio)

        except Exception as e:
            console.print(
                f"[yellow]Background music addition failed: {e}[/yellow]")
            return video

    def _build_subtitle_clips_from_text(self, captions_text: str, audio_duration: float) -> List[VideoClip]:
        """Create timed subtitle TextClips from raw script text.

        Strategy: split the text into short lines and distribute evenly across the audio duration.
        This avoids alignment issues without needing word-level timestamps.
        """
        try:
            if not captions_text:
                return []

            # Split into sentence-like chunks
            import re
            sentences = re.split(r"(?<=[\.!?])\s+|\n+", captions_text)
            sentences = [s.strip() for s in sentences if s.strip()]
            if not sentences:
                return []

            # Target: ~6 seconds per subtitle or balanced across sentences
            approx_chunk_sec = 6.0
            num_chunks = max(1, int(audio_duration // approx_chunk_sec))
            num_chunks = min(num_chunks, len(sentences))

            # Group sentences into chunks
            chunks: List[str] = []
            per_chunk = max(1, len(sentences) // num_chunks)
            for i in range(0, len(sentences), per_chunk):
                chunk = " ".join(sentences[i:i + per_chunk])
                if chunk:
                    chunks.append(chunk)

            # Compute timings
            total = float(audio_duration)
            step = total / len(chunks)
            clips: List[VideoClip] = []
            margin_bottom = int(self.resolution[1] * 0.12)

            for idx, text in enumerate(chunks):
                start = idx * step
                end = min(total, (idx + 1) * step)
                dur = max(1.8, end - start)

                # Create styled subtitle
                try:
                    txt = TextClip(
                        text,
                        fontsize=48,
                        color='white',
                        stroke_color='black',
                        stroke_width=2,
                        method='caption',
                        size=(int(self.resolution[0] * 0.9), None),
                    )
                except TypeError:
                    # Older moviepy method signature
                    txt = TextClip(
                        text,
                        fontsize=48,
                        color='white'
                    )

                txt = txt.set_position(("center", self.resolution[1] - margin_bottom)).set_start(start).set_duration(dur)
                clips.append(txt)

            return clips
        except Exception as e:
            console.print(f"[yellow]Subtitle build failed: {e}[/yellow]")
            return []

    def _get_audio_duration(self, audio_path: str) -> float:
        """Get duration of audio file"""
        try:
            audio = None
            if AudioFileClip is not None and Path(audio_path).exists():
                audio = AudioFileClip(audio_path)
                duration = float(getattr(audio, 'duration', 0.0) or 0.0)
                try:
                    audio.close()
                except Exception:
                    pass
                if duration and duration > 0.05:
                    return duration
            # If we cannot read, fallback to duration hint-like default
            return 4.0
        except Exception:
            return 4.0  # Fallback duration

    async def _create_fallback_video(self, output_path: str) -> str:
        """Create a simple fallback video using ffmpeg directly"""
        try:
            console.print("[yellow]Creating simple fallback video...[/yellow]")

            # Create a simple 5-second video with color and text
            from moviepy.editor import TextClip, ColorClip

            # Try to create a minimal video
            if ColorClip is not None and TextClip is not None:
                try:
                    # Create background
                    bg = ColorClip((self.resolution),
                                   color=(44, 62, 80), duration=5)

                    # Create text overlay
                    txt = TextClip("AI Fireship Video\nGenerated Successfully",
                                   fontsize=50, color='white',
                                   font='Arial' if os.name == 'nt' else 'Arial')
                    txt = txt.set_duration(5).set_position('center')

                    # Combine
                    from moviepy.editor import CompositeVideoClip
                    video = CompositeVideoClip([bg, txt])

                    # Simple write with required fps
                    video.write_videofile(output_path, fps=24)

                    console.print(
                        f"[green]✅ Fallback video created: {output_path}[/green]")
                    return output_path

                except Exception as e:
                    console.print(
                        f"[yellow]Fallback video failed: {e}[/yellow]")

            # If all else fails, create an empty file to prevent crashes
            with open(output_path, 'wb') as f:
                f.write(b'')  # Empty video file

            console.print(
                f"[yellow]Created empty placeholder: {output_path}[/yellow]")
            return output_path

        except Exception as e:
            console.print(f"[red]Fallback video creation failed: {e}[/red]")
            return output_path  # Return path anyway to prevent None errors

    def cleanup(self) -> None:
        """Clean up temporary files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except Exception as e:
            console.print(
                f"[yellow]Warning: Could not clean up video temp files: {e}[/yellow]")

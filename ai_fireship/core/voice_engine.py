"""
Advanced Voice Engine using ElevenLabs TTS for high-quality voiceover generation
"""

import asyncio
import os
from typing import List, Optional, Dict, Any
from pathlib import Path
import tempfile
import wave
import json

import httpx
try:
    from elevenlabs import VoiceSettings, Voice
    from elevenlabs.client import AsyncElevenLabs
except ImportError:
    # Fallback for different elevenlabs versions
    VoiceSettings = None
    Voice = None
    AsyncElevenLabs = None
import soundfile as sf
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from .ai_analyzer import Scene, SceneType
from .cache_manager import AssetCacheManager

console = Console()


class VoiceEngine:
    """High-quality voice synthesis using ElevenLabs API"""

    # Curated voices for different content types
    VOICE_PROFILES = {
        "energetic": "UgBBYS2sOqTuMpoF3BR0",  # Adam - energetic male
        "professional": "21m00Tcm4TlvDq8ikWAM",  # Rachel - professional female
        "casual": "AZnzlk1XvdvUeBnXmlld",      # Domi - casual female
        "tech_focused": "EXAVITQu4vr4xnSDxMaL",  # Bella - clear tech voice
        "narrative": "flq6f7yk4E4fJM5XTYuZ",    # Michael - narrative male
    }

    def __init__(self, api_key: str, default_voice: str = "energetic"):
        self.api_key = api_key
        self.has_elevenlabs = AsyncElevenLabs is not None and api_key
        if self.has_elevenlabs:
            try:
                self.client = AsyncElevenLabs(api_key=api_key)
            except Exception:
                self.has_elevenlabs = False
                self.client = None
        else:
            self.client = None
        self.default_voice_id = self.VOICE_PROFILES.get(
            default_voice, default_voice)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fireship_audio_"))
        # Initialize cache manager
        self.cache_manager = AssetCacheManager()

    async def generate_voiceovers(self, scenes: List[Scene]) -> List[str]:
        """Generate high-quality voiceovers for all scenes"""

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:

            task = progress.add_task(
                "🎙️ Generating voiceovers...", total=len(scenes))

            audio_files = []
            for i, scene in enumerate(scenes):
                progress.update(
                    task, description=f"🎙️ Generating voice {i+1}/{len(scenes)}")

                audio_path = await self.generate_scene_audio(scene, f"scene_{i:03d}.mp3", scene_index=i)
                audio_files.append(audio_path)

                progress.advance(task)

            progress.update(task, description="✅ All voiceovers generated")

        return audio_files

    async def generate_scene_audio(self, scene: Scene, filename: str, scene_index: int = 0, require_cache: bool = False) -> str:
        """Generate audio for a single scene with optimal settings.

        If require_cache is True, this will ONLY use a cached voiceover and will not call
        ElevenLabs or fallback TTS. If no cache is found, it raises an exception.
        """

        # DISABLE CACHING - Always regenerate fresh audio
        # Comment out cache check to force regeneration
        # cached_audio = self.cache_manager.get_cached_voice(
        #     scene.content, scene_index)
        # if cached_audio:
        #     # Copy cached file to temp dir with requested filename
        #     output_path = self.temp_dir / filename
        #     import shutil
        #     shutil.copy2(cached_audio, output_path)
        #     return str(output_path)

        # If strict cache reuse is required, do not regenerate
        if require_cache:
            # Still check cache if explicitly required
            cached_audio = self.cache_manager.get_cached_voice(
                scene.content, scene_index)
            if cached_audio:
                output_path = self.temp_dir / filename
                import shutil
                shutil.copy2(cached_audio, output_path)
                return str(output_path)
            raise FileNotFoundError(
                "Required cached voiceover not found for this scene. 'require_cache' is set.")
        
        console.print(f"[yellow]🎙️ Generating fresh audio (no cache)[/yellow]")

        # Select voice based on scene characteristics
        voice_id = self._select_voice_for_scene(scene)

        # Enhance text for TTS (add emphasis, pacing)
        enhanced_text = self._enhance_text_for_tts(scene)

        # Generate audio with scene-specific settings
        audio_settings = self._get_audio_settings_for_scene(scene)

        try:
            # Use ElevenLabs if available, otherwise fallback to basic TTS
            if self.has_elevenlabs:
                audio = await self._generate_with_elevenlabs(
                    text=enhanced_text,
                    voice_id=voice_id,
                    settings=audio_settings
                )
            else:
                # Fallback to basic TTS
                return await self._generate_fallback_audio(scene, filename)

            # Save and post-process
            output_path = self.temp_dir / filename
            await self._save_and_process_audio(audio, output_path, scene)

            # Cache the generated audio (but cache manager will skip it)
            self.cache_manager.cache_voice_asset(
                scene.content, str(output_path), scene_index)

            return str(output_path)

        except Exception as e:
            console.print(f"[red]Error generating audio for scene: {e}[/red]")
            import traceback
            console.print(f"[red]Traceback: {traceback.format_exc()}[/red]")
            # Re-raise exception since user wants ElevenLabs to work, no fallback
            raise Exception(f"ElevenLabs audio generation failed: {e}") from e

    def _select_voice_for_scene(self, scene: Scene) -> str:
        """AI-powered voice selection based on scene content"""

        # Map scene types to voice profiles
        voice_mapping = {
            SceneType.INTRO: "energetic",
            SceneType.CODE_DEMO: "tech_focused",
            SceneType.EXPLANATION: "professional",
            SceneType.COMPARISON: "analytical",
            SceneType.CONCLUSION: "narrative",
        }

        # Consider emotional tone
        if scene.emotional_tone == "humorous":
            return self.VOICE_PROFILES["casual"]
        elif scene.emotional_tone == "dramatic":
            return self.VOICE_PROFILES["narrative"]
        elif scene.emotional_tone == "excited":
            return self.VOICE_PROFILES["energetic"]

        # Use scene type mapping
        voice_style = voice_mapping.get(scene.scene_type, "professional")
        return self.VOICE_PROFILES.get(voice_style, self.default_voice_id)

    def _enhance_text_for_tts(self, scene: Scene) -> str:
        """Enhance text with SSML-like markers for better TTS"""
        text = scene.content
        # ElevenLabs plain-text mode: strip any SSML-like markers to avoid errors
        text = text.replace("<", "").replace(">", "")

        # Add emphasis to key words
        for word in scene.voice_emphasis:
            text = text.replace(
                word, f"<emphasis level='strong'>{word}</emphasis>")

        # Add pacing based on scene type - make everything faster for Fireship-style
        if scene.scene_type == SceneType.CODE_DEMO:
            # Still relatively fast for code explanations
            text = text
        elif scene.emotional_tone == "excited":
            # Very fast, energetic pacing
            text = text

        # Remove unnecessary pauses and make speech more compact
        text = text.replace("...", "").replace("  ", " ").strip()

        return text

    def _get_audio_settings_for_scene(self, scene: Scene):
        """Generate optimal voice settings for each scene"""

        # ULTRA FAST settings for maximum speed - Fireship style
        stability = 0.0   # MINIMUM stability = MAXIMUM speech speed
        similarity_boost = 1.0  # Maximum quality to maintain clarity at ultra speed
        style = 1.0  # Maximum expressiveness for engaging delivery
        use_speaker_boost = True

        # All scene types get ultra-fast delivery
        if scene.emotional_tone == "excited":
            stability = 0.03  # Insanely fast for excitement
            style = 0.99      # Maximum expressiveness
        elif scene.emotional_tone == "serious":
            stability = 0.08  # Still ultra fast but slightly more controlled
            style = 0.90      # High expressiveness 
        elif scene.scene_type == SceneType.CODE_DEMO:
            stability = 0.07  # Ultra fast but clear for technical content
            similarity_boost = 0.99  # Maximum clarity for code explanations

        if VoiceSettings is not None:
            return VoiceSettings(
                stability=stability,
                similarity_boost=similarity_boost,
                style=style,
                use_speaker_boost=use_speaker_boost
            )
        else:
            # Return dict for fallback
            return {
                "stability": stability,
                "similarity_boost": similarity_boost,
                "style": style,
                "use_speaker_boost": use_speaker_boost
            }

    async def _generate_with_elevenlabs(
        self,
        text: str,
        voice_id: str,
        settings
    ) -> bytes:
        """Generate audio using ElevenLabs API"""

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"

        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.api_key
        }

        # Handle both VoiceSettings object and dict
        if hasattr(settings, 'stability'):
            voice_settings = {
                "stability": settings.stability,
                "similarity_boost": settings.similarity_boost,
                "style": settings.style,
                "use_speaker_boost": settings.use_speaker_boost
            }
        else:
            voice_settings = settings

        data = {
            "text": text,
            "model_id": "eleven_turbo_v2",  # Ultra-fast turbo model for rapid speech
            "voice_settings": voice_settings
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, json=data, headers=headers)
            response.raise_for_status()
            return response.content

    async def _save_and_process_audio(
        self,
        audio_data: bytes,
        output_path: Path,
        scene: Scene
    ) -> None:
        """Save audio and apply post-processing effects"""

        # Save raw audio
        with open(output_path, "wb") as f:
            f.write(audio_data)

        # Apply scene-specific audio processing
        await self._apply_audio_effects(output_path, scene)

    async def _apply_audio_effects(self, audio_path: Path, scene: Scene) -> None:
        """Apply audio effects based on scene characteristics"""

        try:
            # Load audio
            audio_data, sample_rate = sf.read(str(audio_path))

            # Apply effects based on scene type
            if scene.scene_type == SceneType.INTRO:
                # Add slight reverb effect for intro
                audio_data = self._apply_reverb(audio_data, sample_rate)

            elif scene.emotional_tone == "excited":
                # Increase energy with subtle compression
                audio_data = self._apply_compression(audio_data)

            elif scene.scene_type == SceneType.CODE_DEMO:
                # Enhance clarity for code explanations
                audio_data = self._enhance_clarity(audio_data, sample_rate)

            # SPEED UP AUDIO BY 1.5x - This actually works!
            audio_data = self._speed_up_audio(audio_data, sample_rate, speed_factor=1.5)
            console.print("[green]🚀 Audio sped up by 1.5x[/green]")
            
            # Normalize audio levels
            audio_data = self._normalize_audio(audio_data)

            # Save processed audio
            sf.write(str(audio_path), audio_data, sample_rate)

        except Exception as e:
            console.print(
                f"[yellow]Warning: Audio processing failed: {e}[/yellow]")

    def _apply_reverb(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Add subtle reverb effect"""
        # Simple reverb using delay and feedback
        delay_samples = int(0.1 * sample_rate)  # 100ms delay
        reverb = np.zeros_like(audio)

        if len(audio.shape) == 1:  # Mono
            reverb[delay_samples:] = audio[:-delay_samples] * 0.3
        else:  # Stereo
            reverb[delay_samples:] = audio[:-delay_samples] * 0.3

        return audio + reverb

    def _apply_compression(self, audio: np.ndarray) -> np.ndarray:
        """Apply dynamic range compression"""
        threshold = 0.5
        ratio = 4.0

        compressed = np.copy(audio)
        mask = np.abs(compressed) > threshold
        compressed[mask] = threshold + (compressed[mask] - threshold) / ratio

        return compressed

    def _enhance_clarity(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Enhance clarity for speech"""
        try:
            from scipy import signal

            # High-pass filter at 80 Hz
            nyquist = sample_rate / 2
            high_cutoff = 80 / nyquist
            b, a = signal.butter(4, high_cutoff, btype='high')

            if len(audio.shape) == 1:
                filtered = signal.filtfilt(b, a, audio)
            else:
                filtered = np.zeros_like(audio)
                for i in range(audio.shape[1]):
                    filtered[:, i] = signal.filtfilt(b, a, audio[:, i])

            return filtered
        except ImportError:
            # Return original audio if scipy not available
            return audio

    def _speed_up_audio(self, audio: np.ndarray, sample_rate: int, speed_factor: float = 1.5) -> np.ndarray:
        """Speed up audio by given factor using time stretching"""
        try:
            # Try librosa first for best quality
            import librosa
            console.print("[green]Using librosa for high-quality time stretching[/green]")
            # Time-stretch without changing pitch
            if len(audio.shape) == 1:  # Mono
                return librosa.effects.time_stretch(audio, rate=speed_factor)
            else:  # Stereo
                return librosa.effects.time_stretch(audio.T, rate=speed_factor).T
        except ImportError:
            # Fallback: Use scipy for proper resampling if available
            try:
                from scipy import signal
                console.print("[cyan]Using scipy for audio resampling[/cyan]")
                # Calculate new length for speed-up
                new_length = int(len(audio) / speed_factor)
                
                if len(audio.shape) == 1:  # Mono
                    return signal.resample(audio, new_length)
                else:  # Stereo
                    return signal.resample(audio, new_length, axis=0)
            except ImportError:
                # Last resort: Use numpy interpolation for proper speed-up
                console.print("[yellow]Using numpy interpolation for speed-up[/yellow]")
                
                # Calculate new length
                original_length = len(audio)
                new_length = int(original_length / speed_factor)
                
                # Create new time indices
                original_indices = np.arange(original_length)
                new_indices = np.linspace(0, original_length - 1, new_length)
                
                if len(audio.shape) == 1:  # Mono
                    return np.interp(new_indices, original_indices, audio)
                else:  # Stereo
                    result = np.zeros((new_length, audio.shape[1]))
                    for channel in range(audio.shape[1]):
                        result[:, channel] = np.interp(new_indices, original_indices, audio[:, channel])
                    return result
        except Exception as e:
            console.print(f"[red]Speed-up failed: {e}, using original audio[/red]")
            return audio
    
    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio levels"""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val * 0.95  # Avoid clipping
        return audio

    async def _generate_fallback_audio(self, scene: Scene, filename: str) -> str:
        """Generate fallback audio using basic TTS"""
        try:
            # Use basic TTS as fallback
            import asyncio
            from gtts import gTTS

            def generate_tts():
                tts = gTTS(text=scene.content, lang='en', slow=False)
                output_path = self.temp_dir / filename
                tts.save(str(output_path))
                return str(output_path)

            # Run TTS in thread pool since it's synchronous
            loop = asyncio.get_event_loop()
            output_path = await loop.run_in_executor(None, generate_tts)

            console.print(
                "[yellow]Using fallback TTS (install ElevenLabs API key for better quality)[/yellow]")
            return output_path

        except Exception as e:
            console.print(f"[red]Fallback TTS also failed: {e}[/red]")
            # Create silence as last resort
            return await self._generate_silence(scene.duration_hint, filename)

    async def _generate_silence(self, duration: float, filename: str) -> str:
        """Generate silence audio file"""
        sample_rate = 44100
        samples = int(duration * sample_rate)
        silence = np.zeros(samples)

        output_path = self.temp_dir / filename
        sf.write(str(output_path), silence, sample_rate)

        return str(output_path)

    def cleanup(self) -> None:
        """Clean up temporary audio files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except Exception as e:
            console.print(
                f"[yellow]Warning: Could not clean up temp files: {e}[/yellow]")

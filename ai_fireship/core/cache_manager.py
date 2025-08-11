"""
Asset Cache Manager for preserving generated content
"""

import os
import json
import hashlib
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import tempfile

from rich.console import Console

console = Console()


class AssetCacheManager:
    """Manages caching of generated assets (voice, memes) to prevent loss on failure"""
    
    def __init__(self, cache_dir: Optional[str] = None, max_age_days: int = 7):
        self.cache_dir = Path(cache_dir or Path.home() / ".ai_fireship_cache")
        self.max_age_days = max_age_days
        
        # Create cache structure
        self.cache_dir.mkdir(exist_ok=True)
        self.voice_cache_dir = self.cache_dir / "voice"
        self.memes_cache_dir = self.cache_dir / "memes" 
        self.metadata_cache_dir = self.cache_dir / "metadata"
        
        for dir_path in [self.voice_cache_dir, self.memes_cache_dir, self.metadata_cache_dir]:
            dir_path.mkdir(exist_ok=True)
    
    def _get_content_hash(self, content: str) -> str:
        """Generate hash for content to use as cache key"""
        return hashlib.md5(content.encode('utf-8')).hexdigest()[:12]
    
    def cache_voice_asset(self, content: str, voice_file_path: str, scene_index: int = 0) -> str:
        """Cache a generated voice file"""
        try:
            content_hash = self._get_content_hash(content)
            cache_key = f"{content_hash}_scene_{scene_index}"
            
            # Copy voice file to cache
            cached_voice_path = self.voice_cache_dir / f"{cache_key}.mp3"
            shutil.copy2(voice_file_path, cached_voice_path)
            
            # Store metadata
            metadata = {
                "content_preview": content[:100],
                "original_path": voice_file_path,
                "cached_at": datetime.now().isoformat(),
                "scene_index": scene_index,
                "file_size": os.path.getsize(voice_file_path)
            }
            
            metadata_path = self.metadata_cache_dir / f"{cache_key}_voice.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            console.print(f"[dim green]🎙️ Cached voice: {cache_key}[/dim green]")
            return str(cached_voice_path)
            
        except Exception as e:
            console.print(f"[yellow]Warning: Could not cache voice asset: {e}[/yellow]")
            return voice_file_path
    
    def get_cached_voice(self, content: str, scene_index: int = 0) -> Optional[str]:
        """Retrieve cached voice file if available"""
        try:
            content_hash = self._get_content_hash(content)
            cache_key = f"{content_hash}_scene_{scene_index}"
            
            cached_voice_path = self.voice_cache_dir / f"{cache_key}.mp3"
            metadata_path = self.metadata_cache_dir / f"{cache_key}_voice.json"
            
            if cached_voice_path.exists() and metadata_path.exists():
                # Check if cache is still valid
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                cached_time = datetime.fromisoformat(metadata["cached_at"])
                if datetime.now() - cached_time < timedelta(days=self.max_age_days):
                    console.print(f"[dim cyan]🎙️ Using cached voice: {cache_key}[/dim cyan]")
                    return str(cached_voice_path)
                else:
                    # Cache expired, remove it
                    cached_voice_path.unlink(missing_ok=True)
                    metadata_path.unlink(missing_ok=True)
            
            return None
            
        except Exception as e:
            console.print(f"[yellow]Warning: Could not retrieve cached voice: {e}[/yellow]")
            return None
    
    def cache_meme_asset(self, content: str, meme_file_path: str, meme_index: int = 0, meme_metadata: Optional[Dict] = None) -> str:
        """Cache a generated meme file"""
        try:
            content_hash = self._get_content_hash(content)
            cache_key = f"{content_hash}_meme_{meme_index}"
            
            # Get file extension
            original_ext = Path(meme_file_path).suffix
            cached_meme_path = self.memes_cache_dir / f"{cache_key}{original_ext}"
            
            # Copy meme file to cache
            shutil.copy2(meme_file_path, cached_meme_path)
            
            # Store metadata
            metadata = {
                "content_preview": content[:100],
                "original_path": meme_file_path,
                "cached_at": datetime.now().isoformat(),
                "meme_index": meme_index,
                "file_size": os.path.getsize(meme_file_path),
                "meme_data": meme_metadata or {}
            }
            
            metadata_path = self.metadata_cache_dir / f"{cache_key}_meme.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            console.print(f"[dim magenta]🎨 Cached meme: {cache_key}[/dim magenta]")
            return str(cached_meme_path)
            
        except Exception as e:
            console.print(f"[yellow]Warning: Could not cache meme asset: {e}[/yellow]")
            return meme_file_path
    
    def get_cached_meme(self, content: str, meme_index: int = 0) -> Optional[str]:
        """Retrieve cached meme file if available"""
        try:
            content_hash = self._get_content_hash(content)
            cache_key = f"{content_hash}_meme_{meme_index}"
            
            # Check for different possible extensions
            for ext in ['.jpg', '.png', '.gif', '.jpeg']:
                cached_meme_path = self.memes_cache_dir / f"{cache_key}{ext}"
                metadata_path = self.metadata_cache_dir / f"{cache_key}_meme.json"
                
                if cached_meme_path.exists() and metadata_path.exists():
                    # Check if cache is still valid
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    
                    cached_time = datetime.fromisoformat(metadata["cached_at"])
                    if datetime.now() - cached_time < timedelta(days=self.max_age_days):
                        console.print(f"[dim cyan]🎨 Using cached meme: {cache_key}{ext}[/dim cyan]")
                        return str(cached_meme_path)
                    else:
                        # Cache expired, remove it
                        cached_meme_path.unlink(missing_ok=True)
                        metadata_path.unlink(missing_ok=True)
            
            return None
            
        except Exception as e:
            console.print(f"[yellow]Warning: Could not retrieve cached meme: {e}[/yellow]")
            return None
    
    def cache_session_metadata(self, session_id: str, session_data: Dict[str, Any]):
        """Cache session metadata for recovery"""
        try:
            session_file = self.metadata_cache_dir / f"session_{session_id}.json"
            session_data["cached_at"] = datetime.now().isoformat()
            
            with open(session_file, 'w') as f:
                json.dump(session_data, f, indent=2)
            
            console.print(f"[dim blue]📝 Cached session: {session_id}[/dim blue]")
            
        except Exception as e:
            console.print(f"[yellow]Warning: Could not cache session metadata: {e}[/yellow]")
    
    def get_cached_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached session metadata"""
        try:
            session_file = self.metadata_cache_dir / f"session_{session_id}.json"
            
            if session_file.exists():
                with open(session_file, 'r') as f:
                    session_data = json.load(f)
                
                cached_time = datetime.fromisoformat(session_data["cached_at"])
                if datetime.now() - cached_time < timedelta(days=self.max_age_days):
                    console.print(f"[dim cyan]📝 Found cached session: {session_id}[/dim cyan]")
                    return session_data
                else:
                    # Session expired
                    session_file.unlink(missing_ok=True)
            
            return None
            
        except Exception as e:
            console.print(f"[yellow]Warning: Could not retrieve cached session: {e}[/yellow]")
            return None
    
    def cleanup_old_cache(self):
        """Remove cache files older than max_age_days"""
        try:
            cutoff_time = datetime.now() - timedelta(days=self.max_age_days)
            removed_count = 0
            
            # Clean up metadata files (which contain timestamps)
            for metadata_file in self.metadata_cache_dir.glob("*.json"):
                try:
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                    
                    cached_time = datetime.fromisoformat(metadata["cached_at"])
                    if cached_time < cutoff_time:
                        # Remove metadata file
                        metadata_file.unlink()
                        
                        # Remove corresponding asset file
                        if "voice" in metadata_file.name:
                            cache_key = metadata_file.stem.replace("_voice", "")
                            asset_file = self.voice_cache_dir / f"{cache_key}.mp3"
                        else:  # meme
                            cache_key = metadata_file.stem.replace("_meme", "")
                            # Find asset file with any extension
                            for ext in ['.jpg', '.png', '.gif', '.jpeg']:
                                asset_file = self.memes_cache_dir / f"{cache_key}{ext}"
                                if asset_file.exists():
                                    asset_file.unlink()
                                    break
                        
                        removed_count += 1
                        
                except Exception as e:
                    console.print(f"[yellow]Warning cleaning {metadata_file}: {e}[/yellow]")
            
            if removed_count > 0:
                console.print(f"[dim green]🧹 Cleaned up {removed_count} old cache entries[/dim green]")
                
        except Exception as e:
            console.print(f"[yellow]Warning during cache cleanup: {e}[/yellow]")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        try:
            voice_files = list(self.voice_cache_dir.glob("*.mp3"))
            meme_files = list(self.memes_cache_dir.glob("*"))
            metadata_files = list(self.metadata_cache_dir.glob("*.json"))
            
            total_size = 0
            for file_path in voice_files + meme_files + metadata_files:
                try:
                    total_size += file_path.stat().st_size
                except OSError:
                    pass
            
            return {
                "voice_files": len(voice_files),
                "meme_files": len(meme_files),
                "metadata_files": len(metadata_files),
                "total_size_mb": total_size / (1024 * 1024),
                "cache_dir": str(self.cache_dir)
            }
            
        except Exception as e:
            console.print(f"[yellow]Warning getting cache stats: {e}[/yellow]")
            return {"error": str(e)}
    
    def clear_cache(self):
        """Clear all cache files"""
        try:
            removed_count = 0
            
            for cache_subdir in [self.voice_cache_dir, self.memes_cache_dir, self.metadata_cache_dir]:
                for file_path in cache_subdir.iterdir():
                    if file_path.is_file():
                        file_path.unlink()
                        removed_count += 1
            
            console.print(f"[green]🧹 Cleared {removed_count} cache files[/green]")
            
        except Exception as e:
            console.print(f"[red]Error clearing cache: {e}[/red]")
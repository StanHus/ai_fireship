"""
Visual Engine with DALL-E 3 for dynamic image and meme generation
"""

import asyncio
import os
import random
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import tempfile
import json
from dataclasses import dataclass
from enum import Enum

import httpx
from openai import AsyncOpenAI
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import cv2
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
import urllib.parse
import base64

from .ai_analyzer import Scene, SceneType
from .cache_manager import AssetCacheManager
from .meme_strategy_engine import MemeStrategyEngine, MemeStrategy

console = Console()


class VisualStyle(Enum):
    MEME = "meme"
    DIAGRAM = "diagram"
    CODE_VISUALIZATION = "code_viz"
    ABSTRACT_CONCEPT = "abstract"
    TECH_ILLUSTRATION = "tech_illus"


@dataclass
class GeneratedVisual:
    """Represents a generated visual asset"""
    path: str
    style: VisualStyle
    relevance_score: float
    description: str
    duration_hint: float


class MemeApiEngine:
    """Multi-endpoint meme API integration with themed support"""

    def __init__(self, openai_api_key: str):
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)
        self.theme_subreddit_cache = {}

    async def _get_theme_from_content(self, content_text: str) -> str:
        """Determine the primary theme of the content using AI."""
        console.print("[dim]🧠 Determining script theme via AI...[/dim]")
        try:
            prompt = f"""Analyze the following script and determine its primary theme.
            The theme should be a short, 1-3 word phrase.
            Examples: 'AI Development', 'Startup Life', 'Coaching and Mentorship', 'Cybersecurity', 'Fitness Goals'.

            Script:
            ---
            {content_text[:1500]}
            ---

            Primary Theme:"""
            response = await self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=20,
                temperature=0.1,
            )
            theme = response.choices[0].message.content.strip().replace(
                '"', '')
            console.print(
                f"[green]✅ AI identified theme:[/green] [bold cyan]{theme}[/bold cyan]")
            return theme
        except Exception as e:
            console.print(
                f"[yellow]AI theme detection failed: {e}. Defaulting to 'General Tech'.[/yellow]")
            return "General Tech"

    async def _find_subreddits_for_theme(self, theme: str) -> List[str]:
        """Find relevant meme subreddits for a given theme using web search."""
        if theme in self.theme_subreddit_cache:
            console.print(
                f"[dim]Found cached subreddits for theme '{theme}'[/dim]")
            return self.theme_subreddit_cache[theme]

        console.print(
            f"[dim]🌐 Searching for subreddits related to '{theme}' memes...[/dim]")
        try:
            search_results = await default_api.google_web_search(query=f"funny {theme} memes reddit OR subreddit")

            subreddits = []
            if search_results and search_results.get('results'):
                for result in search_results['results']:
                    url = result.get('link', '')
                    if 'reddit.com/r/' in url:
                        try:
                            subreddit = 'r/' + url.split('r/')[1].split('/')[0]
                            if subreddit not in subreddits:
                                subreddits.append(subreddit.replace('r/', ''))
                        except IndexError:
                            continue

            if not subreddits:
                raise ValueError("No subreddits found in search results.")

            # Limit to top 5 for quality
            subreddits = subreddits[:5]

            console.print(
                f"[green]Found subreddits for '{theme}': {subreddits}[/green]")
            self.theme_subreddit_cache[theme] = subreddits
            return subreddits
        except Exception as e:
            console.print(
                f"[yellow]Subreddit search failed for theme '{theme}': {e}. Using defaults.[/yellow]")
            # Fallback to general subreddits if web search fails
            default_subreddits = ["memes", "dankmemes", "funny"]
            self.theme_subreddit_cache[theme] = default_subreddits
            return default_subreddits

    async def fetch_memes_for_script(self, content_text: str, keywords: List[str], count: int = 5) -> List[dict]:
        """Fetches memes dynamically based on the script's content and theme."""

        # 1. Determine theme from content
        theme = await self._get_theme_from_content(content_text)

        # 2. Find relevant sources for the theme
        subreddits = await self._find_subreddits_for_theme(theme)

        # 3. Fetch memes from these sources
        console.print(
            f"[cyan]🎯 Fetching memes for theme '{theme}' from {subreddits}...[/cyan]")
        all_memes = []
        async with httpx.AsyncClient(timeout=10.0) as client:
            for subreddit in subreddits:
                try:
                    # Fetch more memes than needed to allow for filtering
                    url = f"{self.api_configs['d3vd_meme']['base_url']}/{subreddit}/{count * 2}"
                    response = await client.get(url)
                    if response.status_code == 200:
                        data = response.json()
                        memes = data.get("memes", []) if isinstance(data, dict) else data if isinstance(
                            data, list) else [data] if isinstance(data, dict) else []
                        for meme in memes:
                            meme['source_subreddit'] = subreddit
                        all_memes.extend(memes)
                except Exception as e:
                    console.print(
                        f"[yellow]Failed to fetch from r/{subreddit}: {e}[/yellow]")

        # 4. De-duplicate
        seen_urls = set()
        unique_memes = []
        for meme in all_memes:
            url = meme.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_memes.append(meme)

        console.print(
            f"[dim]Found {len(unique_memes)} unique memes to evaluate...[/dim]")

        # 5. Filter and rank by relevance (will be implemented next)
        # For now, just return the top unique memes
        console.print(
            f"[green]✅ Selected {len(unique_memes[:count])} memes from a pool of {len(unique_memes)}[/green]")
        return unique_memes[:count]

        # Multi-API configuration
    def __init__(self, openai_api_key: str):
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)
        self.theme_subreddit_cache = {}
        self.api_configs = {
            "d3vd_meme": {
                "base_url": "https://meme-api.com/gimme",
            }
        }

        # Themed meme categories
        self.meme_themes = {
            "programming": {
                "keywords": ["code", "bug", "debug", "javascript", "python", "react", "api", "github", "stackoverflow"],
                "subreddits": ["ProgrammerHumor", "programmingmemes", "coding", "softwaregore"],
                "templates": ["drake", "fry", "buzz", "both", "pigeon", "woman_yelling_cat", "gru"]
            },
            "work": {
                "keywords": ["deadline", "meeting", "boss", "project", "productivity", "burnout", "remote"],
                "subreddits": ["antiwork", "WorkReform", "careerguidance"],
                "templates": ["drake", "success", "both", "chair", "disaster_girl"]
            },
            "ai_tech": {
                "keywords": ["ai", "machine learning", "artificial intelligence", "automation", "chatgpt", "llm"],
                "subreddits": ["singularity", "MachineLearning", "artificial"],
                "templates": ["expanding_brain", "astronaut", "drake", "buzz", "pigeon"]
            },
            "general_humor": {
                "keywords": ["funny", "humor", "joke", "meme", "lol", "comedy"],
                "subreddits": ["memes", "dankmemes", "me_irl", "wholesomememes"],
                "templates": ["drake", "fry", "both", "success", "pigeon"]
            }
        }

        # Popular meme/image sources (fallback)
        self.meme_sources = [
            "imgflip.com",
            "knowyourmeme.com",
            "reddit.com/r/ProgrammerHumor",
            "reddit.com/r/memes",
            "9gag.com"
        ]

        # Unsplash API for high-quality images (free tier)
        self.unsplash_access_key = "your_unsplash_key"  # Can be added to env

    def _calculate_theme_relevance(self, meme: dict, content_text: str, keywords: List[str], theme: str) -> float:
        """Calculate detailed relevance score based on theme and keywords."""
        title = meme.get("title", "").lower()
        content_lower = content_text.lower()
        score = 0.0

        # Direct keyword matches (high value)
        for keyword in keywords:
            if keyword.lower() in title:
                score += 3.0

        # Theme alignment (very high value)
        if theme.lower() in title:
            score += 5.0  # Strong bonus for direct theme match

        # Check for presence of keywords from the content in the meme title
        # This is a more general way to check for content alignment
        for keyword in keywords:
            if keyword.lower() in title:
                score += 2.0  # Bonus for keywords from the script

        # Popularity bonus (but less important than relevance)
        ups = meme.get("ups", 0)
        if ups > 5000:
            score += 1.0
        elif ups > 1000:
            score += 0.5

        return score

    def _calculate_concept_relevance(self, meme: dict, concept: dict, keywords: List[str]) -> float:
        """Calculate relevance score for concept-matched memes"""
        title = meme.get("title", "").lower()
        score = 0.0

        # Concept term matching (higher weight)
        concept_terms = concept["query"].lower().split()
        for term in concept_terms:
            if term in title:
                score += 3.0

        # Keyword matching
        for keyword in keywords:
            if keyword.lower() in title:
                score += 2.0

        # Programming specificity bonus
        specific_prog_terms = ["javascript", "python", "react",
                               "css", "html", "api", "git", "bug", "error", "undefined"]
        for term in specific_prog_terms:
            if term in title:
                score += 1.5

        # Popularity bonus
        ups = meme.get("ups", 0)
        if ups > 5000:
            score += 2.0
        elif ups > 1000:
            score += 1.0
        elif ups > 500:
            score += 0.5

        return score

    def _filter_by_theme_relevance(self, memes: List[dict], content_text: str, keywords: List[str], theme: str) -> List[dict]:
        """Filters and ranks memes based on their relevance to the script's theme and keywords."""
        filtered = []
        content_lower = content_text.lower()

        for meme in memes:
            if not self._is_meme_appropriate(meme):
                continue

            title = meme.get("title", "").lower()

            # Calculate content-specific relevance using the dedicated method
            content_relevance = self._calculate_theme_relevance(
                meme, content_text, keywords, theme)

            # Only include memes with decent relevance
            if content_relevance >= 2:  # Minimum relevance score to be considered
                meme["content_relevance"] = content_relevance
                filtered.append(meme)

        # Sort by content relevance
        filtered.sort(key=lambda x: x.get(
            "content_relevance", 0), reverse=True)

        return filtered

    async def _fetch_programming_memes(self, count: int) -> List[dict]:
        """Fetch memes from Programming Meme API"""
        base_url = self.api_configs["programming_meme"]["base_url"]
        memes = []

        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                # Fetch random programming memes
                response = await client.get(f"{base_url}/memes/random")

                if response.status_code == 200:
                    data = response.json()

                    # Convert to standard format
                    if isinstance(data, dict):
                        meme = {
                            "url": data.get("url", data.get("image")),
                            "title": data.get("title", "Programming Meme"),
                            "subreddit": "programming",
                            "author": data.get("author", "unknown"),
                            "ups": data.get("upvotes", 100),
                            "nsfw": False
                        }
                        memes.append(meme)
                    elif isinstance(data, list):
                        for item in data[:count]:
                            meme = {
                                "url": item.get("url", item.get("image")),
                                "title": item.get("title", "Programming Meme"),
                                "subreddit": "programming",
                                "author": item.get("author", "unknown"),
                                "ups": item.get("upvotes", 100),
                                "nsfw": False
                            }
                            memes.append(meme)

            except Exception as e:
                console.print(
                    f"[yellow]Programming API fetch failed: {e}[/yellow]")

        return memes[:count]

    def _is_meme_appropriate(self, meme: dict) -> bool:
        """Check if meme is appropriate based on title and other criteria"""
        title = meme.get('title', '').lower()

        # Check NSFW flag first
        if meme.get('nsfw', False):
            return False

        # Filter out inappropriate content keywords
        inappropriate_keywords = [
            'nsfw', 'porn', 'sex', 'nude', 'naked', 'explicit', 'adult',
            'political', 'racist', 'hate', 'violence', 'death', 'suicide',
            'drug', 'alcohol', 'drunk', 'controversial', 'offensive',
            'gore', 'blood', 'kill', 'murder', 'nazi', 'hitler'
        ]

        if any(keyword in title for keyword in inappropriate_keywords):
            return False

        # Prefer shorter, clearer titles (likely better memes)
        if len(title) > 200:
            return False

        # Check if it's a proper meme (has ups/score if available)
        ups = meme.get('ups', 0)
        if 'ups' in meme and ups < 10:  # Only filter if ups field exists and is low
            return False

        # Additional quality checks
        if not meme.get('url'):  # Must have valid URL
            return False

        # Check for spoiler content
        if meme.get('spoiler', False):
            return False

        return True


class VisualEngine:
    """Advanced visual generation using DALL-E 3, web search, and image processing"""

    def __init__(self, openai_api_key: str):
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)
        self.meme_api = MemeApiEngine(openai_api_key)
        # gpt-4o Vision meme evaluation settings
        self.enable_meme_evaluation = True
        self.evaluation_threshold = 0.7  # Minimum score to accept a meme

        # GLOBAL deduplication tracking across ALL meme sources
        self.used_templates_global = set()
        self.used_texts_global = set()
        self.used_concepts_global = set()

        # Dynamic feedback system
        self.rejected_patterns = []  # Track patterns that get rejected
        self.successful_patterns = []  # Track patterns that get accepted
        self.generation_stats = {
            "total_generated": 0,
            "total_accepted": 0,
            "total_rejected": 0,
            "by_template": {},
            "by_concept": {}
        }
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fireship_visuals_"))

        # Cache for downloaded images to avoid redownloads
        self.image_cache = {}
        self.cache_dir = self.temp_dir / "cache"
        self.cache_dir.mkdir(exist_ok=True)

        # Initialize asset cache manager
        self.cache_manager = AssetCacheManager()

        # Initialize strategic meme engine
        self.meme_strategy_engine = MemeStrategyEngine(openai_api_key)
        
        console.print("[green]✓ VisualEngine initialized with GLOBAL deduplication[/green]")

        # Fireship-style color palette
        self.brand_colors = {
            "primary": "#FF6B6B",    # Coral red
            "secondary": "#4ECDC4",  # Teal
            "accent": "#45B7D1",     # Blue
            "dark": "#2C3E50",       # Dark blue
            "light": "#ECF0F1",      # Light gray
            "warning": "#F39C12",    # Orange
            "success": "#27AE60",    # Green
        }

        # Pre-made meme templates for fast generation
        self.meme_templates = [
            "distracted_boyfriend",
            "drake_pointing",
            "this_is_fine",
            "expanding_brain",
            "change_my_mind",
            "two_buttons",
            "surprised_pikachu"
        ]
    
    def reset_global_tracking(self):
        """Reset global deduplication tracking for new video"""
        self.used_templates_global.clear()
        self.used_texts_global.clear()
        self.used_concepts_global.clear()
        console.print("[blue]🔄 Global meme tracking reset[/blue]")
    
    def is_globally_duplicate(self, template: str, texts: list, concept: str = "") -> bool:
        """Check if meme is a global duplicate"""
        texts_sig = ' '.join(texts).lower().strip()
        
        if template in self.used_templates_global:
            console.print(f"[red]GLOBAL DUPLICATE: Template '{template}' already used[/red]")
            return True
            
        if texts_sig in self.used_texts_global:
            console.print(f"[red]GLOBAL DUPLICATE: Text '{texts_sig[:30]}...' already used[/red]")
            return True
            
        # Check for high similarity with existing texts
        for used_text in self.used_texts_global:
            text_words = set(texts_sig.split())
            used_words = set(used_text.split())
            if len(text_words) > 0 and len(used_words) > 0:
                overlap = len(text_words & used_words)
                similarity = overlap / max(len(text_words), len(used_words))
                if similarity > 0.8:  # 80% similarity threshold
                    console.print(f"[red]GLOBAL SIMILARITY: {similarity:.2f} with existing meme[/red]")
                    return True
        
        return False
    
    def track_globally(self, template: str, texts: list, concept: str = ""):
        """Add meme to global tracking"""
        texts_sig = ' '.join(texts).lower().strip()
        self.used_templates_global.add(template)
        self.used_texts_global.add(texts_sig)
        if concept:
            self.used_concepts_global.add(concept.lower())
        console.print(f"[dim green]✓ Tracked globally: {template} - {texts_sig[:30]}...[/dim green]")

    async def generate_scene_visuals(self, scenes: List[Scene]) -> List[List[GeneratedVisual]]:
        """Generate visual assets for all scenes"""

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:

            task = progress.add_task(
                "🎨 Generating visuals...", total=len(scenes))

            all_visuals = []
            for i, scene in enumerate(scenes):
                progress.update(
                    task, description=f"🎨 Creating visuals {i+1}/{len(scenes)}")

                scene_visuals = await self.generate_visuals_for_scene(scene, i)
                all_visuals.append(scene_visuals)

                progress.advance(task)

            progress.update(task, description="✅ All visuals generated")

        return all_visuals

    async def generate_visuals_for_scene(self, scene: Scene, scene_index: int) -> List[GeneratedVisual]:
        """Generate visuals for a single scene based on AI analysis"""
        visuals = []

        # Determine visual needs based on scene analysis
        if scene.meme_opportunity > 0.6 and scene.emotional_tone == "humorous":
            # High meme opportunity - generate meme
            meme = await self._generate_meme(scene, scene_index)
            if meme:
                visuals.append(meme)

        if scene.scene_type == SceneType.CODE_DEMO:
            # Generate code visualization
            code_viz = await self._generate_code_visualization(scene, scene_index)
            if code_viz:
                visuals.append(code_viz)

        # Always generate at least one background/concept image
        concept_image = await self._generate_concept_image(scene, scene_index)
        if concept_image:
            visuals.append(concept_image)

        # Generate additional visuals if scene is long
        if scene.duration_hint > 6.0:
            extra_visual = await self._generate_supplementary_visual(scene, scene_index)
            if extra_visual:
                visuals.append(extra_visual)

        return visuals

    async def _generate_meme(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate a relevant meme using web search + DALL-E 3 fallback"""

        # Try to fetch relevant web memes first
        web_meme = await self._fetch_web_meme(scene, scene_index)
        if web_meme:
            return web_meme

        # Fallback to DALL-E 3 generation if web memes fail
        try:
            meme_prompt = self._create_meme_prompt(scene)

            response = await self.openai_client.images.generate(
                model="dall-e-2",  # Faster than DALL-E 3
                prompt=meme_prompt,
                size="512x512",    # Smaller for speed
                n=1
            )

            image_url = response.data[0].url
            image_path = await self._download_and_save_image(
                image_url,
                f"meme_{scene_index}.png"
            )

            processed_path = await self._apply_meme_styling(image_path)

            return GeneratedVisual(
                path=processed_path,
                style=VisualStyle.MEME,
                relevance_score=scene.meme_opportunity,
                description=f"AI Generated Meme: {scene.content[:50]}...",
                duration_hint=min(3.0, scene.duration_hint * 0.4)
            )

        except Exception as e:
            console.print(
                f"[yellow]DALL-E meme generation failed: {e}[/yellow]")
            return await self._create_fallback_meme(scene, scene_index)

    async def _fetch_web_meme(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Fetch themed meme using new multi-API system with fallback to custom generation"""
        try:
            # Check cache first
            cached_meme = self.cache_manager.get_cached_meme(
                scene.content, scene_index)
            if cached_meme:
                return GeneratedVisual(
                    path=cached_meme,
                    style=VisualStyle.MEME,
                    relevance_score=scene.meme_opportunity * 1.5,
                    description="Cached themed meme",
                    duration_hint=min(3.0, scene.duration_hint * 0.4)
                )

            console.print(
                f"[cyan]🎯 Fetching themed memes for scene content...[/cyan]")

            # Try to fetch content-specific memes first (highest quality)
            try:
                themed_memes = await self.meme_api.fetch_memes_for_script(
                    content_text=scene.content,
                    keywords=scene.keywords,
                    count=3
                )

                if themed_memes:
                    # Use the best themed meme
                    best_meme = themed_memes[0]
                    meme_url = best_meme["url"]

                    console.print(
                        f"[green]✅ Found themed meme: {best_meme.get('title', 'Unknown')}[/green]")

                    image_path = await self._download_and_save_image(
                        meme_url,
                        f"themed_meme_{scene_index}.jpg"
                    )

                    if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                        processed_path = await self._apply_meme_styling(image_path)

                        # Cache the themed meme
                        meme_metadata = {
                            "type": "themed",
                            "source": best_meme.get("subreddit", "unknown"),
                            "title": best_meme.get("title", ""),
                            "url": meme_url,
                            "relevance_score": best_meme.get("relevance_score", 1.0)
                        }
                        self.cache_manager.cache_meme_asset(
                            scene.content, processed_path, scene_index, meme_metadata)

                        return GeneratedVisual(
                            path=processed_path,
                            style=VisualStyle.MEME,
                            relevance_score=scene.meme_opportunity *
                            best_meme.get("relevance_score", 1.5),
                            description=f"Themed: {best_meme.get('title', 'Meme')[:20]}...",
                            duration_hint=min(3.0, scene.duration_hint * 0.4)
                        )

            except Exception as e:
                console.print(
                    f"[yellow]Themed meme fetch failed: {e}[/yellow]")

            # Fallback to custom meme generation
            console.print(
                "[cyan]📝 Falling back to custom meme generation...[/cyan]")
            return await self._generate_custom_fallback_meme(scene, scene_index)

        except Exception as e:
            console.print(
                f"[yellow]Web meme fetch failed: {e}[/yellow]")

        return None

    async def _generate_custom_fallback_meme(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate custom meme as fallback when themed memes aren't available"""
        try:
            # Generate meme text based on scene content and keywords
            meme_data = await self._generate_meme_content(scene)
            if not meme_data:
                return None

            template, top_text, bottom_text = meme_data

            # Create meme URL using memegen.link API
            meme_url = self._create_memegen_url_legacy(
                template, top_text, bottom_text)

            console.print(
                f"[dim cyan]Generated: {template} - '{top_text}' / '{bottom_text}'[/dim cyan]")

            # Download the generated meme
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(meme_url)

                if response.status_code == 200:
                    try:
                        image_path = await self._download_and_save_image(
                            meme_url,
                            f"custom_meme_{scene_index}.jpg"
                        )

                        # Verify image was downloaded successfully
                        if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                            processed_path = await self._apply_meme_styling(image_path)

                            # Cache the generated meme
                            meme_metadata = {
                                "type": "custom",
                                "template": template,
                                "top_text": top_text,
                                "bottom_text": bottom_text,
                                "url": meme_url
                            }
                            self.cache_manager.cache_meme_asset(
                                scene.content, processed_path, scene_index, meme_metadata)

                            console.print(
                                f"[green]✅ Generated custom meme: {template}[/green]")

                            return GeneratedVisual(
                                path=processed_path,
                                style=VisualStyle.MEME,
                                relevance_score=scene.meme_opportunity * 1.2,  # Moderate bonus for custom
                                description=f"Custom: {top_text[:20]}...",
                                duration_hint=min(
                                    3.0, scene.duration_hint * 0.4)
                            )

                    except Exception as e:
                        console.print(
                            f"[yellow]Failed to download custom meme: {e}[/yellow]")

        except Exception as e:
            console.print(
                f"[yellow]Custom meme generation failed: {e}[/yellow]")

        return None

    async def _generate_meme_content(self, scene: Scene) -> Optional[tuple]:
        """Generate meme template and text based on scene content using AI"""
        try:
            # Create a prompt for AI to generate relevant meme content
            content_summary = scene.content[:200] + \
                ("..." if len(scene.content) > 200 else "")
            keywords_str = ", ".join(scene.keywords[:5])

            system_prompt = f"""You are a meme generator for tech content. Based on the provided content and keywords, select an appropriate meme template and create witty, relatable text.

Popular meme templates available:
- drake: two-panel drake pointing (disapproval/approval)
- buzz: Buzz Lightyear "X everywhere" 
- fry: Futurama Fry suspicious/thinking
- doge: Doge "much wow" format
- db: Distracted Boyfriend (guy looking at another girl)
- cmm: Change My Mind (Steven Crowder table)
- gb: Galaxy Brain (4-panel expanding brain)
- both: "Why not both?" girl
- pigeon: "Is this a [X]?" butterfly meme
- woman_yelling_cat: woman pointing/cat at table
- gru: Gru's Plan (4-panel plan gone wrong)
- success: Success Kid (fist pump baby)
- blb: Bad Luck Brian (unfortunate situations)
- dwight: Schrute Facts (Dwight explaining)
- interesting: Most Interesting Man ("I don't always...")
- awesome: Socially Awesome Penguin (green background)
- awkward: Socially Awkward Penguin (blue background)
- afraid: Too Afraid to Ask Andy
- philosoraptor: Thinking Raptor (philosophical questions)
- clever: Clever Girl (Jurassic Park)
- insanity: Insanity Wolf (extreme actions)
- bihw: "It ain't much but it's honest work"
- fwp: First World Problems (suburban girl)
- cbg: Comic Book Guy ("worst [X] ever")
- roll_safe: Roll Safe (guy tapping temple)
- older: "It's an older code, but it checks out"
- chair: American Chopper argument
- cheems: Cheems (doge with speech impediment)
- disaster_girl: Disaster Girl (girl smiling at fire)
- bad: "Your X is bad and you should feel bad"
- astronaut: "Wait it's all X?" "Always has been"
- bender: "I'm gonna build my own X with blackjack"
- captain: "Look at me, I'm the captain now"
- ch: Captain Hindsight ("If you wanted X, you should have Y")
- cryingfloor: Crying on Floor
- crazypills: "I feel like I'm taking crazy pills"

Content: {content_summary}
Keywords: {keywords_str}

Return ONLY in this format:
TEMPLATE: template_name
TOP: top text (keep under 40 chars)
BOTTOM: bottom text (keep under 40 chars, can be empty for single-text memes)

Make it funny, relatable to developers/tech workers, and relevant to the content."""

            response = await self.openai_client.chat.completions.create(
                model="gpt-4o",  # Use GPT-4.1 for better meme creativity
                messages=[
                    {"role": "system", "content": system_prompt}
                ],
                max_completion_tokens=15000
            )

            result = response.choices[0].message.content.strip()

            # Parse the response
            template = None
            top_text = ""
            bottom_text = ""

            for line in result.split('\n'):
                line = line.strip()
                if line.startswith('TEMPLATE:'):
                    template = line.replace('TEMPLATE:', '').strip()
                elif line.startswith('TOP:'):
                    top_text = line.replace('TOP:', '').strip()
                elif line.startswith('BOTTOM:'):
                    bottom_text = line.replace('BOTTOM:', '').strip()

            if template and top_text:
                return (template, top_text, bottom_text)

        except Exception as e:
            console.print(
                f"[yellow]AI meme content generation failed: {e}[/yellow]")

        # Fallback to simple template selection
        return self._get_fallback_meme_content(scene)

    def _get_fallback_meme_content(self, scene: Scene) -> tuple:
        """Fallback meme content generation without AI"""
        # Simple template selection based on keywords
        tech_keywords = ['javascript', 'python',
                         'code', 'bug', 'error', 'programming']
        work_keywords = ['deadline', 'meeting', 'boss', 'project', 'team']

        if any(kw in scene.keywords for kw in tech_keywords):
            return ("fry", "Not sure if bug", "Or feature")
        elif any(kw in scene.keywords for kw in work_keywords):
            return ("drake", "Working overtime", "Work-life balance")
        else:
            return ("both", "Good code", "Why not both?")

    def _create_memegen_url(self, template: str, texts: List[str]) -> str:
        """Create a memegen.link URL for multi-panel memes"""
        # Clean and encode text for URL
        def clean_text(text: str) -> str:
            if not text:
                return "_"
            # Replace spaces with underscores, handle special characters
            text = text.replace(" ", "_")
            text = text.replace("?", "~q")
            text = text.replace("!", "~e")  # Fix exclamation mark encoding
            text = text.replace("%", "~p")
            text = text.replace("#", "~h")
            text = text.replace("/", "~s")
            text = text.replace("\\", "~b")
            text = text.replace('"', "''")
            text = text.replace(":", "~c")  # Fix colon encoding
            # Remove any other problematic characters
            import re
            text = re.sub(r'[^a-zA-Z0-9_~\'\']', '', text)
            return text

        # Clean all texts
        cleaned_texts = [clean_text(text) for text in texts]

        # Handle different panel counts
        if len(cleaned_texts) >= 4:
            # 4-panel meme (gru, galaxy brain)
            url = f"https://api.memegen.link/images/{template}/{'/'.join(cleaned_texts[:4])}.jpg"
        elif len(cleaned_texts) >= 2:
            # 2-panel meme (drake, distracted boyfriend)
            url = f"https://api.memegen.link/images/{template}/{cleaned_texts[0]}/{cleaned_texts[1]}.jpg"
        elif len(cleaned_texts) >= 1:
            # 1-panel meme (success kid, fry)
            url = f"https://api.memegen.link/images/{template}/{cleaned_texts[0]}.jpg"
        else:
            # Empty fallback
            url = f"https://api.memegen.link/images/{template}/_.jpg"

        return url

    def _create_memegen_url_legacy(self, template: str, top_text: str, bottom_text: str = "") -> str:
        """Legacy method for backward compatibility"""
        texts = [top_text]
        if bottom_text:
            texts.append(bottom_text)
        return self._create_memegen_url(template, texts)

    async def _evaluate_meme_with_gpt4_vision(self, image_url: str, meme_context: str = "", strategy: Optional[MemeStrategy] = None) -> Dict[str, Any]:
        """Evaluate a meme using gpt-4o Vision for quality control"""
        if not self.enable_meme_evaluation:
            return {"accepted": True, "score": 0.8, "reason": "Evaluation disabled"}

        try:
            console.print(
                "[dim]🔍 Evaluating meme with gpt-4o Vision...[/dim]")

            # Prepare evaluation context
            context_text = f"Content context: {meme_context[:200]}" if meme_context else "General programming meme"
            if strategy:
                context_text += f"\nConcept: {strategy.concept}"
                context_text += f"\nTexts: {', '.join(strategy.texts)}"

            evaluation_prompt = f"""You are an expert meme evaluator for developer/programming content. 
            
Evaluate this meme on a scale of 0.0 to 1.0 based on:
1. **Visual Quality**: Is the image clear, readable, and well-formatted?
2. **Programming Relevance**: Does it relate to coding, development, or tech work?
3. **Humor Factor**: Is it genuinely funny or relatable to developers?
4. **Text Readability**: Can you clearly read all text overlays?
5. **Meme Format**: Does it follow proper meme conventions?

Context: {context_text}

Respond with JSON only:
{{
    "score": 0.85,
    "accepted": true,
    "visual_quality": 0.9,
    "programming_relevance": 0.8,
    "humor_factor": 0.9,
    "text_readability": 0.8,
    "format_correctness": 0.9,
    "reasoning": "Clear text, funny concept about debugging, proper drake format"
}}

IMPORTANT: 
- Score 0.7+ = accepted
- Score below 0.7 = rejected  
- Be generous with programming humor
- Focus on developer relatability"""

            response = await self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": evaluation_prompt},
                            {"type": "image_url", "image_url": {"url": image_url}}
                        ]
                    }
                ],
                max_completion_tokens=1000
            )

            result_text = response.choices[0].message.content.strip()

            # Check if response is empty or invalid
            if not result_text:
                console.print(
                    "[yellow]Empty response from gpt-4o Vision, accepting by default[/yellow]")
                return {"accepted": True, "score": 0.75, "reason": "Empty response - defaulting to accept"}

            # Parse JSON response
            try:
                # Try to find JSON in the response (sometimes there's extra text)
                json_start = result_text.find('{')
                json_end = result_text.rfind('}') + 1

                if json_start >= 0 and json_end > json_start:
                    json_str = result_text[json_start:json_end]
                    evaluation = json.loads(json_str)
                else:
                    # No JSON found, try parsing the whole response
                    evaluation = json.loads(result_text)

                if not isinstance(evaluation.get("score"), (int, float)):
                    raise ValueError("Invalid score in response")

                # Ensure boolean accepted field
                evaluation["accepted"] = evaluation.get(
                    "score", 0) >= self.evaluation_threshold

                if evaluation["accepted"]:
                    console.print(
                        f"[green]✅ Meme accepted (score: {evaluation['score']:.2f})[/green]")
                else:
                    console.print(
                        f"[yellow]❌ Meme rejected (score: {evaluation['score']:.2f}) - {evaluation.get('reasoning', 'Low quality')}[/yellow]")

                return evaluation

            except (json.JSONDecodeError, ValueError) as e:
                console.print(
                    f"[yellow]Failed to parse evaluation response: {e}[/yellow]")
                console.print(
                    f"[dim]Raw response: {result_text[:200]}...[/dim]")

                # Try to extract score from text if JSON parsing fails
                import re
                score_match = re.search(
                    r'score["\s]*:?\s*([0-9.]+)', result_text.lower())
                if score_match:
                    try:
                        score = float(score_match.group(1))
                        accepted = score >= self.evaluation_threshold
                        console.print(
                            f"[cyan]Extracted score from text: {score:.2f}[/cyan]")
                        return {"accepted": accepted, "score": score, "reason": "Extracted from text"}
                    except ValueError:
                        pass

                # Final fallback: accept the meme if we can't parse anything
                return {"accepted": True, "score": 0.75, "reason": "Parse error - defaulting to accept"}

        except Exception as e:
            console.print(
                f"[yellow]Meme evaluation failed: {e} - Accepting by default[/yellow]")
            return {"accepted": True, "score": 0.75, "reason": f"Evaluation error: {str(e)}"}

    async def _generate_alternative_meme(self, original_strategy: MemeStrategy, text_context: str, attempt: int = 1) -> Optional[Tuple[str, MemeStrategy]]:
        """Generate an alternative meme when the original is rejected"""
        if attempt > 3:  # Max 3 attempts
            console.print(
                "[yellow]Max regeneration attempts reached, using fallback[/yellow]")
            return None

        console.print(
            f"[dim]🔄 Generating alternative meme (attempt {attempt})...[/dim]")

        # Create modified strategy with different template or texts
        alternative_templates = ["drake", "fry", "buzz", "both", "dwight"]
        alternative_template = random.choice(
            [t for t in alternative_templates if t != original_strategy.template])

        # Modify the concept slightly for variation
        alternative_concept = f"{original_strategy.concept} (alt {attempt})"

        # Use the meme strategy engine to generate a new strategy
        try:
            meme_engine = MemeStrategyEngine(self.openai_client.api_key)
            strategies = await meme_engine.generate_strategic_memes(text_context, total_needed=1)

            if strategies:
                strategy = strategies[0]
                meme_url = self._create_memegen_url(
                    strategy.template, strategy.texts)
                return meme_url, strategy
            else:
                # Fallback to simple alternative
                alternative_texts = [
                    "When code works first try",
                    "When it breaks in production"
                ]
                alternative_strategy = MemeStrategy(
                    template=alternative_template,
                    texts=alternative_texts,
                    concept=alternative_concept,
                    relevance_score=0.7,
                    content_segment=text_context,
                    panel_count=2
                )
                meme_url = self._create_memegen_url(
                    alternative_strategy.template, alternative_strategy.texts)
                return meme_url, alternative_strategy

        except Exception as e:
            console.print(
                f"[yellow]Alternative generation failed: {e}[/yellow]")
            return None

    def _record_meme_feedback(self, strategy: MemeStrategy, evaluation: Dict[str, Any], accepted: bool):
        """Record feedback to improve future meme generation"""
        self.generation_stats["total_generated"] += 1

        if accepted:
            self.generation_stats["total_accepted"] += 1
            self.successful_patterns.append({
                "template": strategy.template,
                "texts": strategy.texts,
                "concept": strategy.concept,
                "score": evaluation.get("score", 0.8),
                "evaluation_details": evaluation
            })
        else:
            self.generation_stats["total_rejected"] += 1
            self.rejected_patterns.append({
                "template": strategy.template,
                "texts": strategy.texts,
                "concept": strategy.concept,
                "score": evaluation.get("score", 0.5),
                "rejection_reason": evaluation.get("reasoning", "Unknown"),
                "evaluation_details": evaluation
            })

        # Update template stats
        template_stats = self.generation_stats["by_template"].get(
            strategy.template, {"accepted": 0, "rejected": 0})
        if accepted:
            template_stats["accepted"] += 1
        else:
            template_stats["rejected"] += 1
        self.generation_stats["by_template"][strategy.template] = template_stats

        # Update concept stats
        concept_stats = self.generation_stats["by_concept"].get(
            strategy.concept, {"accepted": 0, "rejected": 0})
        if accepted:
            concept_stats["accepted"] += 1
        else:
            concept_stats["rejected"] += 1
        self.generation_stats["by_concept"][strategy.concept] = concept_stats

        # Keep only recent patterns (last 50 of each type)
        if len(self.successful_patterns) > 50:
            self.successful_patterns = self.successful_patterns[-50:]
        if len(self.rejected_patterns) > 50:
            self.rejected_patterns = self.rejected_patterns[-50:]

    def _get_feedback_insights(self) -> str:
        """Generate insights from collected feedback to improve meme generation"""
        if self.generation_stats["total_generated"] < 5:
            return "Insufficient data for insights."

        insights = []

        # Template performance analysis
        template_performance = {}
        for template, stats in self.generation_stats["by_template"].items():
            total = stats["accepted"] + stats["rejected"]
            if total > 0:
                success_rate = stats["accepted"] / total
                template_performance[template] = success_rate

        # Find best and worst performing templates
        if template_performance:
            best_template = max(
                template_performance.items(), key=lambda x: x[1])
            worst_template = min(
                template_performance.items(), key=lambda x: x[1])
            insights.append(
                f"Best template: {best_template[0]} ({best_template[1]:.1%} success)")
            if worst_template[1] < 0.5:
                insights.append(
                    f"Avoid template: {worst_template[0]} ({worst_template[1]:.1%} success)")

        # Common rejection reasons
        rejection_reasons = {}
        for pattern in self.rejected_patterns[-20:]:  # Last 20 rejections
            reason = pattern["rejection_reason"]
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

        if rejection_reasons:
            most_common_reason = max(
                rejection_reasons.items(), key=lambda x: x[1])
            insights.append(f"Common rejection: {most_common_reason[0]}")

        # Success pattern analysis
        successful_concepts = [p["concept"]
                               for p in self.successful_patterns[-10:]]
        if successful_concepts:
            insights.append(
                f"Recent successful concepts: {', '.join(set(successful_concepts))}")

        return " | ".join(insights) if insights else "No specific patterns identified yet."

    async def _generate_improved_meme_strategy(self, text_context: str, previous_strategy: Optional[MemeStrategy] = None) -> MemeStrategy:
        """Generate a meme strategy using feedback insights"""

        insights = self._get_feedback_insights()

        # Get template preferences based on feedback
        template_preferences = []
        for template, stats in self.generation_stats["by_template"].items():
            total = stats["accepted"] + stats["rejected"]
            if total > 2:  # At least 3 attempts
                success_rate = stats["accepted"] / total
                if success_rate >= 0.7:
                    template_preferences.append(template)

        # Fallback to default good templates if no clear preferences
        if not template_preferences:
            template_preferences = ["drake", "fry", "buzz", "both", "success"]

        # Create enhanced prompt with feedback insights
        enhanced_context = f"""
{text_context}

FEEDBACK INSIGHTS: {insights}

TEMPLATE PREFERENCES: {', '.join(template_preferences)}

PREVIOUS ATTEMPT: {previous_strategy.template if previous_strategy else 'None'} - {previous_strategy.concept if previous_strategy else 'None'}

AVOID THESE PATTERNS:
{chr(10).join([f"- {p['concept']}: {p['rejection_reason']}" for p in self.rejected_patterns[-5:]])}

USE THESE SUCCESSFUL PATTERNS AS INSPIRATION:
{chr(10).join([f"- {p['concept']} (score: {p['score']:.2f})" for p in self.successful_patterns[-5:]])}
"""

        # Generate strategy using the meme strategy engine with enhanced context
        meme_engine = MemeStrategyEngine(self.openai_client.api_key)
        strategies = await meme_engine.generate_strategic_memes(enhanced_context, total_needed=1)

        if strategies:
            return strategies[0]
        else:
            # Fallback to simple strategy
            preferred_template = random.choice(template_preferences)
            return MemeStrategy(
                template=preferred_template,
                texts=["Code finally works", "Better not touch it"],
                concept="Developer anxiety",
                relevance_score=0.8,
                content_segment=text_context,
                panel_count=2
            )

    def display_generation_statistics(self):
        """Display statistics about meme generation and feedback"""
        if self.generation_stats["total_generated"] == 0:
            return

        console.print("\n" + "="*60)
        console.print("📊 [bold blue]MEME GENERATION STATISTICS[/bold blue]")
        console.print("="*60)

        total = self.generation_stats["total_generated"]
        accepted = self.generation_stats["total_accepted"]
        rejected = self.generation_stats["total_rejected"]

        console.print(f"Total Generated: {total}")
        console.print(f"Accepted: {accepted} ({accepted/total:.1%})")
        console.print(f"Rejected: {rejected} ({rejected/total:.1%})")

        # Template performance
        if self.generation_stats["by_template"]:
            console.print("\n🎨 Template Performance:")
            for template, stats in self.generation_stats["by_template"].items():
                total_template = stats["accepted"] + stats["rejected"]
                success_rate = stats["accepted"] / \
                    total_template if total_template > 0 else 0
                console.print(
                    f"  {template}: {stats['accepted']}/{total_template} ({success_rate:.1%})")

        # Recent feedback insights
        insights = self._get_feedback_insights()
        if insights != "No specific patterns identified yet.":
            console.print(f"\n💡 Insights: {insights}")

        console.print("="*60)

    def _select_most_relevant_meme(self, memes: List[dict], keywords: List[str]) -> dict:
        """Select the most relevant meme based on enhanced keyword matching and quality"""
        if not memes:
            return {}

        best_score = 0
        best_meme = memes[0]  # Default to first meme

        for meme in memes:
            title = meme.get('title', '').lower()
            score = 0

            # Score based on keyword matches in title
            for keyword in keywords:
                if keyword.lower() in title:
                    score += 3  # Exact keyword match (increased weight)

                # Partial matches for compound keywords
                if any(part in title for part in keyword.lower().split()):
                    score += 1.5

            # Enhanced programming-related bonus
            prog_terms = [
                'code', 'programming', 'dev', 'developer', 'bug', 'error',
                'javascript', 'python', 'react', 'api', 'database', 'server',
                'frontend', 'backend', 'framework', 'library', 'algorithm',
                'deployment', 'testing', 'debug', 'stackoverflow', 'github',
                'pull request', 'merge', 'commit', 'repo', 'docker', 'ci/cd'
            ]
            for term in prog_terms:
                if term in title:
                    score += 2.0  # Higher bonus for tech terms

            # Bonus for work/productivity related terms (relevant to AI coaching content)
            work_terms = [
                'work', 'job', 'boss', 'meeting', 'deadline', 'productivity',
                'efficiency', 'time', 'schedule', 'task', 'project', 'team',
                'management', 'stress', 'burnout', 'remote', 'office'
            ]
            for term in work_terms:
                if term in title:
                    score += 1.8

            # Quality indicators
            ups = meme.get('ups', 0)
            if ups > 1000:
                score += 1.0  # Popular memes are usually better
            elif ups > 500:
                score += 0.5

            # Prefer shorter, clearer titles
            if len(title) < 50:
                score += 0.5
            elif len(title) > 150:
                score -= 0.5

            if score > best_score:
                best_score = score
                best_meme = meme

        return best_meme

    async def _generate_concept_image(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate concept visualization using DALL-E 3"""
        try:
            # Create sophisticated prompt for concept illustration
            concept_prompt = self._create_concept_prompt(scene)

            response = await self.openai_client.images.generate(
                model="dall-e-2",  # Faster
                prompt=concept_prompt,
                size="512x512",     # Smaller for speed
                n=1
            )

            image_url = response.data[0].url
            image_path = await self._download_and_save_image(
                image_url,
                f"concept_{scene_index}.png"
            )

            # Apply Fireship-style branding
            branded_path = await self._apply_fireship_branding(image_path)

            return GeneratedVisual(
                path=branded_path,
                style=VisualStyle.TECH_ILLUSTRATION,
                relevance_score=0.8,
                description=f"Concept: {scene.content[:50]}...",
                duration_hint=scene.duration_hint * 0.7
            )

        except Exception as e:
            console.print(f"[yellow]Concept generation failed: {e}[/yellow]")
            return await self._create_fallback_visual(scene, scene_index)

    async def _generate_code_visualization(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate code-focused visualization"""
        try:
            # Create code-specific prompt
            code_prompt = self._create_code_prompt(scene)

            response = await self.openai_client.images.generate(
                model="dall-e-3",
                prompt=code_prompt,
                size="1792x1024",
                quality="hd",
                style="natural",
                n=1
            )

            image_url = response.data[0].url
            image_path = await self._download_and_save_image(
                image_url,
                f"code_{scene_index}.png"
            )

            # Apply code-specific styling
            styled_path = await self._apply_code_styling(image_path)

            return GeneratedVisual(
                path=styled_path,
                style=VisualStyle.CODE_VISUALIZATION,
                relevance_score=0.9,
                description=f"Code viz: {scene.content[:50]}...",
                duration_hint=scene.duration_hint * 0.8
            )

        except Exception as e:
            console.print(f"[yellow]Code visualization failed: {e}[/yellow]")
            return None

    def _create_meme_prompt(self, scene: Scene) -> str:
        """Create DALL-E prompt for meme generation"""
        keywords_str = ", ".join(scene.keywords[:3])

        meme_prompts = [
            f"A humorous internet meme about {keywords_str}, programming humor, relatable developer struggles, cartoon style, bright colors, text overlay space",
            f"Funny meme template featuring {keywords_str}, developer life, coding problems, meme format with clear areas for text",
            f"Internet meme style illustration about {keywords_str}, programming jokes, tech humor, social media friendly format"
        ]

        return random.choice(meme_prompts)

    def _create_concept_prompt(self, scene: Scene) -> str:
        """Create DALL-E prompt for concept illustration"""
        keywords_str = ", ".join(scene.keywords[:5])

        style_prompts = {
            "tech_focused": f"Modern technical illustration of {keywords_str}, clean design, tech aesthetic, gradients, minimal style",
            "abstract": f"Abstract visualization of {keywords_str}, geometric shapes, modern art, tech colors, conceptual design",
            "diagram": f"Professional diagram showing {keywords_str}, infographic style, clean layout, corporate design"
        }

        prompt_key = scene.visual_style if scene.visual_style in style_prompts else "tech_focused"
        return style_prompts[prompt_key]

    def _create_code_prompt(self, scene: Scene) -> str:
        """Create DALL-E prompt for code visualization"""
        keywords_str = ", ".join(scene.keywords[:3])

        return f"Code editor screenshot showing {keywords_str}, syntax highlighting, dark theme, programming environment, clean code, modern IDE interface"

    async def _download_and_save_image(self, url: str, filename: str) -> str:
        """Download image from URL and save locally with caching"""

        # Check cache first
        cache_key = url
        if cache_key in self.image_cache:
            cached_path = self.image_cache[cache_key]
            if Path(cached_path).exists():
                # Copy to new location with requested filename
                new_path = self.temp_dir / filename
                import shutil
                shutil.copy2(cached_path, new_path)
                return str(new_path)

        # Download new image
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url)
                response.raise_for_status()

                # Save to cache
                cache_filename = f"cached_{hash(url) % 10000}.jpg"
                cache_path = self.cache_dir / cache_filename

                with open(cache_path, "wb") as f:
                    f.write(response.content)

                # Save to requested location
                image_path = self.temp_dir / filename
                with open(image_path, "wb") as f:
                    f.write(response.content)

                # Update cache
                self.image_cache[cache_key] = str(cache_path)

                return str(image_path)

        except Exception as e:
            raise Exception(f"Failed to download {url}: {e}")

    async def _apply_fireship_branding(self, image_path: str) -> str:
        """Apply Fireship-style branding to image"""
        try:
            img = Image.open(image_path)

            # Create overlay with brand colors
            overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Add subtle gradient overlay
            gradient = self._create_gradient_overlay(img.size)
            img = Image.alpha_composite(img.convert('RGBA'), gradient)

            # Add corner accent
            accent_color = self.brand_colors["primary"]
            self._add_corner_accent(draw, img.size, accent_color)

            # Apply overlay
            img = Image.alpha_composite(img, overlay)

            # Save branded version
            branded_path = image_path.replace('.png', '_branded.png')
            img.convert('RGB').save(branded_path, 'PNG', quality=95)

            return branded_path

        except Exception as e:
            console.print(f"[yellow]Branding failed: {e}[/yellow]")
            return image_path

    async def _apply_meme_styling(self, image_path: str) -> str:
        """Apply meme-specific styling"""
        try:
            img = Image.open(image_path)

            # Enhance contrast for meme readability
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.2)

            # Add slight blur for depth
            img = img.filter(ImageFilter.UnsharpMask(
                radius=1, percent=120, threshold=3))

            # Save processed version
            processed_path = image_path.replace('.png', '_meme.png')
            img.save(processed_path, 'PNG', quality=90)

            return processed_path

        except Exception as e:
            console.print(f"[yellow]Meme styling failed: {e}[/yellow]")
            return image_path

    async def _apply_code_styling(self, image_path: str) -> str:
        """Apply code-specific styling"""
        try:
            img = Image.open(image_path)

            # Add terminal/IDE-like border
            border_size = 20
            bordered = Image.new('RGB',
                                 (img.width + border_size*2,
                                  img.height + border_size*2),
                                 self.brand_colors["dark"])
            bordered.paste(img, (border_size, border_size))

            # Save styled version
            styled_path = image_path.replace('.png', '_code.png')
            bordered.save(styled_path, 'PNG', quality=95)

            return styled_path

        except Exception as e:
            console.print(f"[yellow]Code styling failed: {e}[/yellow]")
            return image_path

    def _create_gradient_overlay(self, size: Tuple[int, int]) -> Image.Image:
        """Create gradient overlay for branding"""
        gradient = Image.new('RGBA', size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(gradient)

        # Create subtle gradient from corner
        for i in range(size[0] // 4):
            alpha = int(30 * (1 - i / (size[0] // 4)))
            color = (*self._hex_to_rgb(self.brand_colors["primary"]), alpha)
            draw.rectangle([0, 0, i*4, size[1]], fill=color)

        return gradient

    def _add_corner_accent(self, draw: ImageDraw.Draw, size: Tuple[int, int], color: str) -> None:
        """Add corner accent element"""
        accent_size = min(size) // 10
        rgb_color = self._hex_to_rgb(color)

        # Top right corner triangle
        points = [
            (size[0] - accent_size, 0),
            (size[0], 0),
            (size[0], accent_size)
        ]
        draw.polygon(points, fill=rgb_color)

    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    async def _create_fallback_meme(self, scene: Scene, scene_index: int) -> GeneratedVisual:
        """Create fallback meme using local generation"""
        try:
            # Create simple meme with text
            img = Image.new('RGB', (800, 600), self.brand_colors["dark"])
            draw = ImageDraw.Draw(img)

            # Try to load a nice font
            try:
                font = ImageFont.truetype("Arial", 36)
                small_font = ImageFont.truetype("Arial", 24)
            except:
                font = ImageFont.load_default()
                small_font = font

            # Add meme text
            meme_text = f"When {scene.keywords[0] if scene.keywords else 'coding'}"
            draw.text((400, 200), meme_text, font=font,
                      fill="white", anchor="mm")

            bottom_text = "Goes exactly as planned"
            draw.text((400, 450), bottom_text, font=font,
                      fill="white", anchor="mm")

            # Save fallback meme
            fallback_path = self.temp_dir / f"fallback_meme_{scene_index}.png"
            img.save(fallback_path, 'PNG')

            return GeneratedVisual(
                path=str(fallback_path),
                style=VisualStyle.MEME,
                relevance_score=0.5,
                description="Fallback meme",
                duration_hint=2.0
            )

        except Exception as e:
            console.print(f"[red]Fallback meme creation failed: {e}[/red]")
            return None

    async def _create_fallback_visual(self, scene: Scene, scene_index: int) -> GeneratedVisual:
        """Create fallback visual when AI generation fails"""
        try:
            # Create gradient background with text
            img = Image.new('RGB', (1792, 1024), self.brand_colors["dark"])

            # Create gradient
            for y in range(img.height):
                # Gradient from dark to lighter
                r = int(44 + (y / img.height) * 50)
                g = int(62 + (y / img.height) * 30)
                b = int(80 + (y / img.height) * 20)

                for x in range(img.width):
                    img.putpixel((x, y), (r, g, b))

            draw = ImageDraw.Draw(img)

            # Add scene content as overlay
            try:
                font = ImageFont.truetype("Arial", 48)
            except:
                font = ImageFont.load_default()

            # Wrap text
            words = scene.content.split()
            lines = []
            current_line = []

            for word in words:
                current_line.append(word)
                if len(' '.join(current_line)) > 40:  # Approximate character limit
                    lines.append(' '.join(current_line[:-1]))
                    current_line = [word]

            if current_line:
                lines.append(' '.join(current_line))

            # Draw text lines
            start_y = img.height // 2 - (len(lines) * 30)
            for i, line in enumerate(lines):
                draw.text((img.width // 2, start_y + i * 60),
                          line, font=font, fill="white", anchor="mm")

            # Save fallback
            fallback_path = self.temp_dir / f"fallback_{scene_index}.png"
            img.save(fallback_path, 'PNG')

            return GeneratedVisual(
                path=str(fallback_path),
                style=VisualStyle.ABSTRACT_CONCEPT,
                relevance_score=0.6,
                description="Fallback visual",
                duration_hint=scene.duration_hint
            )

        except Exception as e:
            console.print(f"[red]Fallback visual creation failed: {e}[/red]")
            return None

    async def _generate_supplementary_visual(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate additional visual for longer scenes"""
        # For now, create a simple transition visual
        return await self._create_transition_visual(scene, scene_index)

    async def _create_transition_visual(self, scene: Scene, scene_index: int) -> GeneratedVisual:
        """Create transition visual between scenes"""
        img = Image.new('RGB', (1792, 1024), self.brand_colors["primary"])

        # Add animated-style elements
        draw = ImageDraw.Draw(img)

        # Add geometric shapes for visual interest
        for i in range(10):
            x = random.randint(0, img.width)
            y = random.randint(0, img.height)
            size = random.randint(20, 100)
            color = random.choice(list(self.brand_colors.values()))
            rgb_color = self._hex_to_rgb(color)

            draw.ellipse([x-size, y-size, x+size, y+size], fill=rgb_color)

        transition_path = self.temp_dir / f"transition_{scene_index}.png"
        img.save(transition_path, 'PNG')

        return GeneratedVisual(
            path=str(transition_path),
            style=VisualStyle.ABSTRACT_CONCEPT,
            relevance_score=0.3,
            description="Transition visual",
            duration_hint=1.0
        )

    async def generate_memes_for_text(self, text: str, count: int = 20, duration_each: float = 5.0) -> List[GeneratedVisual]:
        """Generate mixed collection with AI evaluation for ALL memes and full video coverage."""

        # RESET global tracking for fresh generation
        self.reset_global_tracking()

        # Calculate actual required meme count for faster speech (estimate 25% faster voice)
        # This ensures we generate enough memes to cover the full shortened video duration
        estimated_faster_duration = count * duration_each * 0.75  # 25% faster speech
        required_count = max(count, int(
            estimated_faster_duration / duration_each) + 2)  # +2 buffer

        console.print(
            f"[cyan]🎨 Generating {required_count} mixed memes (Reddit + Custom) for full coverage...[/cyan]")
        console.print(
            f"[dim]📊 Estimated faster video duration: {estimated_faster_duration:.1f}s, using {required_count} memes[/dim]")

        # Mix: 70% custom generated, 30% diverse templates for maximum quality
        custom_count = int(required_count * 0.7)
        variety_count = required_count - custom_count

        all_memes: List[GeneratedVisual] = []

        # 1. Generate custom memes with strategic diversity
        console.print(
            f"[blue]🎯 Generating {custom_count} custom strategic memes...[/blue]")
        self.meme_strategy_engine.reset_tracking()

        try:
            # Try new strategy engine with short timeout
            meme_strategies = await asyncio.wait_for(
                self.meme_strategy_engine.generate_strategic_memes(
                    text, custom_count),
                timeout=60  # 1 minute max
            )
        except asyncio.TimeoutError:
            console.print(
                "[yellow]Strategy engine timeout, using simple approach[/yellow]")
            # Use simple fallback with variety
            meme_strategies = self._generate_simple_varied_strategies(
                text, custom_count)

        # Convert custom strategies to memes with retry logic for rejections
        custom_memes: List[GeneratedVisual] = []
        successful_count = 0
        # Allow up to 2x attempts to handle rejections
        max_attempts = len(meme_strategies) * 2

        for attempt in range(max_attempts):
            if successful_count >= custom_count:
                break  # We have enough memes

            # Use modulo to cycle through strategies if we need more attempts
            strategy = meme_strategies[attempt % len(meme_strategies)]
            i = successful_count  # Use successful count for naming/indexing
            try:
                # Create cache key using texts array format
                texts_str = "_".join(strategy.texts) if hasattr(
                    strategy, 'texts') else f"{strategy.top_text}_{strategy.bottom_text}"
                cache_key = f"{strategy.template}_{texts_str}"
                cached_meme = self.cache_manager.get_cached_meme(cache_key, i)

                if cached_meme:
                    visual = GeneratedVisual(
                        path=cached_meme,
                        style=VisualStyle.MEME,
                        relevance_score=strategy.relevance_score,
                        description=f"Custom: {strategy.template}",
                        duration_hint=duration_each
                    )
                    custom_memes.append(visual)
                    successful_count += 1
                    console.print(
                        f"[green]✅ Used cached meme {successful_count}: {strategy.template}[/green]")
                    continue

                # Generate new meme using strategy (multi-panel support)
                meme_url = self._create_memegen_url(
                    strategy.template,
                    strategy.texts
                )

                console.print(
                    f"[dim cyan]🎯 Strategy {i+1}: {strategy.template} - '{strategy.top_text}' / '{strategy.bottom_text}'[/dim cyan]")

                # Download the meme
                async with httpx.AsyncClient(timeout=15.0) as client:
                    response = await client.get(meme_url)

                    if response.status_code == 200:
                        # First, evaluate meme quality with gpt-4o Vision
                        evaluation = await self._evaluate_meme_with_gpt4_vision(
                            meme_url, text, strategy
                        )

                        # Record feedback for learning
                        accepted = evaluation.get("accepted", True)
                        self._record_meme_feedback(
                            strategy, evaluation, accepted)

                        if not accepted:
                            console.print(
                                f"[yellow]🚫 Rejected meme {i+1}: {evaluation.get('reasoning', 'Low quality')}[/yellow]")

                            # Try to regenerate with improved strategy using feedback
                            improved_strategy = await self._generate_improved_meme_strategy(text, strategy)
                            alternative_url = self._create_memegen_url(
                                improved_strategy.template, improved_strategy.texts)

                            console.print(
                                f"[green]♻️ Generated improved meme: {improved_strategy.template}[/green]")

                            # Re-evaluate the improved alternative
                            alt_evaluation = await self._evaluate_meme_with_gpt4_vision(
                                alternative_url, text, improved_strategy
                            )

                            alt_accepted = alt_evaluation.get("accepted", True)
                            self._record_meme_feedback(
                                improved_strategy, alt_evaluation, alt_accepted)

                            if alt_accepted:
                                meme_url = alternative_url
                                strategy = improved_strategy
                                console.print(
                                    f"[green]✅ Improved meme accepted (score: {alt_evaluation.get('score', 0.8):.2f})[/green]")
                            else:
                                console.print(
                                    f"[yellow]Improved meme also rejected (score: {alt_evaluation.get('score', 0.5):.2f}), trying next strategy[/yellow]")
                                continue  # Try next strategy/attempt

                        image_path = await self._download_and_save_image(
                            meme_url,
                            f"strategic_meme_{i}_{strategy.template}.jpg"
                        )

                        if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                            processed_path = await self._apply_meme_styling(image_path)

                            # Cache the strategic meme
                            meme_metadata = {
                                "template": strategy.template,
                                "top_text": strategy.top_text,
                                "bottom_text": strategy.bottom_text,
                                "concept": strategy.concept,
                                "relevance_score": strategy.relevance_score,
                                "url": meme_url
                            }
                            self.cache_manager.cache_meme_asset(
                                cache_key, processed_path, i, meme_metadata)

                            visual = GeneratedVisual(
                                path=processed_path,
                                style=VisualStyle.MEME,
                                relevance_score=strategy.relevance_score,
                                description=f"Custom: {strategy.template}",
                                duration_hint=duration_each
                            )
                            custom_memes.append(visual)
                            successful_count += 1
                            console.print(
                                f"[green]✅ Generated custom meme {successful_count}: {strategy.template}[/green]")

            except Exception as e:
                console.print(
                    f"[yellow]Custom meme attempt failed: {e}, trying next strategy[/yellow]")
                continue

        # Check if we need additional fallback memes to reach target count
        if successful_count < custom_count:
            missing_count = custom_count - successful_count
            console.print(
                f"[yellow]Need {missing_count} more memes, generating fallbacks...[/yellow]")

            # Generate simple fallback memes to reach the target
            fallback_templates = ["drake", "fry", "buzz", "both", "success"]
            fallback_concepts = [
                ("Code works locally", "Breaks in production"),
                ("Writing tests", "Skipping tests"),
                ("Clean code", "Technical debt"),
                ("Meeting scheduled", "Actually coding"),
                ("Bug found", "Feature request")
            ]

            for j in range(missing_count):
                template = fallback_templates[j % len(fallback_templates)]
                texts = list(fallback_concepts[j % len(fallback_concepts)])

                try:
                    meme_url = self._create_memegen_url(template, texts)

                    # Evaluate ALL fallback memes with gpt-4o Vision
                    console.print(
                        f"[dim]🔍 Evaluating fallback meme with gpt-4o Vision...[/dim]")
                    evaluation = await self._evaluate_meme_with_gpt4_vision(
                        meme_url, text, None
                    )

                    accepted = evaluation.get("accepted", True)
                    if not accepted:
                        console.print(
                            f"[yellow]🚫 Rejected fallback meme {j}: {evaluation.get('reasoning', 'Low quality')}[/yellow]")
                        continue  # Skip this meme if rejected

                    console.print(
                        f"[green]✅ Fallback meme accepted (score: {evaluation.get('score', 0.8):.2f})[/green]")

                    image_path = await self._download_and_save_image(
                        meme_url, f"fallback_meme_{j}_{template}.jpg"
                    )

                    if Path(image_path).exists():
                        visual = GeneratedVisual(
                            path=image_path,
                            style=VisualStyle.MEME,
                            relevance_score=evaluation.get('score', 0.7),
                            description=f"Fallback: {template}",
                            duration_hint=duration_each
                        )
                        custom_memes.append(visual)
                        successful_count += 1
                        console.print(
                            f"[green]✅ Generated fallback meme {successful_count}: {template}[/green]")
                except Exception as e:
                    console.print(
                        f"[yellow]Fallback meme {j} failed: {e}[/yellow]")

        # 2. Generate themed memes from APIs for better coverage
        console.print(
            f"[blue]🎯 Fetching {variety_count} themed memes from APIs...[/blue]")
        try:
            api_memes = await self._fetch_themed_api_memes(text, variety_count, duration_each)
            console.print(
                f"[green]✅ Fetched {len(api_memes)} themed API memes[/green]")
        except Exception as e:
            console.print(
                f"[yellow]API meme fetch failed, using variety fallback: {e}[/yellow]")
            api_memes = await self._create_variety_memes(text, variety_count, duration_each, custom_memes)

        variety_memes = api_memes

        # 3. Combine and shuffle for variety
        all_memes.extend(custom_memes)
        all_memes.extend(variety_memes)

        # Shuffle to mix different types
        import random
        random.shuffle(all_memes)

        console.print(
            f"[green]✅ Generated {len(custom_memes)} strategic + {len(variety_memes)} variety memes (target: {custom_count})![/green]")

        # Display generation statistics with feedback insights
        self.display_generation_statistics()

        # Return all memes (not limited to original count) to ensure full video coverage
        return all_memes[:required_count]

    async def _fetch_themed_api_memes(self, text: str, count: int, duration_each: float) -> List[GeneratedVisual]:
        """Fetch themed memes from multiple APIs"""
        api_memes = []
        keywords = await self._extract_keywords_from_text(text)

        try:
            # Fetch content-specific memes using AI-powered relevance
            themed_meme_data = await self.meme_api.fetch_content_specific_memes(
                content_text=text,
                keywords=keywords,
                count=count * 2  # Get extra to allow for filtering
            )

            console.print(
                f"[dim]Found {len(themed_meme_data)} themed memes to process[/dim]")

            for i, meme_data in enumerate(themed_meme_data):
                if len(api_memes) >= count:
                    break

                try:
                    meme_url = meme_data.get("url")
                    if not meme_url:
                        continue

                    # Evaluate ALL API memes with gpt-4o Vision
                    console.print(
                        f"[dim]🔍 Evaluating API meme {i+1} with gpt-4o Vision...[/dim]")
                    evaluation = await self._evaluate_meme_with_gpt4_vision(
                        meme_url, text, None
                    )

                    accepted = evaluation.get("accepted", True)
                    if not accepted:
                        console.print(
                            f"[yellow]🚫 Rejected API meme {i+1}: {evaluation.get('reasoning', 'Low quality')}[/yellow]")
                        continue  # Skip this meme if rejected

                    console.print(
                        f"[green]✅ API meme accepted (score: {evaluation.get('score', 0.8):.2f})[/green]")

                    # Download and process the meme
                    image_path = await self._download_and_save_image(
                        meme_url, f"api_meme_{i}_{meme_data.get('subreddit', 'unknown')}.jpg"
                    )

                    if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                        processed_path = await self._apply_meme_styling(image_path)

                        api_visual = GeneratedVisual(
                            path=processed_path,
                            style=VisualStyle.MEME,
                            relevance_score=meme_data.get(
                                "relevance_score", evaluation.get('score', 0.7)),
                            description=f"API: {meme_data.get('subreddit', 'r/memes')} - {meme_data.get('title', 'Meme')[:20]}...",
                            duration_hint=duration_each
                        )
                        api_memes.append(api_visual)
                        console.print(
                            f"[green]✅ Added API meme {len(api_memes)}: r/{meme_data.get('subreddit', 'unknown')}[/green]")

                except Exception as e:
                    console.print(
                        f"[yellow]API meme {i+1} processing failed: {e}[/yellow]")
                    continue

        except Exception as e:
            console.print(
                f"[yellow]Themed API meme fetch failed: {e}[/yellow]")
            # Return empty list to trigger fallback
            return []

        console.print(
            f"[cyan]📊 Successfully processed {len(api_memes)}/{count} themed API memes[/cyan]")
        return api_memes

    async def _create_variety_memes(self, text: str, count: int, duration_each: float, used_memes: List[GeneratedVisual]) -> List[GeneratedVisual]:
        """Create variety memes using templates not used in strategic generation"""
        variety_memes: List[GeneratedVisual] = []

        # Extract templates already used
        used_templates = set()
        for meme in used_memes:
            if ":" in meme.description:
                template = meme.description.split(":")[1].strip()
                used_templates.add(template)

        # Full template list for maximum variety
        all_templates = [
            "drake", "gru", "fry", "buzz", "success", "both", "db", "cmm", "gb", "blb",
            "dwight", "interesting", "awesome", "awkward", "afraid", "philosoraptor",
            "clever", "insanity", "bihw", "fwp", "cbg", "roll_safe", "older", "chair",
            "cheems", "disaster_girl", "bad", "astronaut", "bender", "captain", "ch",
            "cryingfloor", "crazypills", "pigeon", "woman_yelling_cat", "ams", "ants",
            "apcr", "atis", "away", "badchoice", "balloon", "bd", "because", "bilbo",
            "biw", "boat", "bongo", "box", "bs", "bus", "cake", "captain_america",
            "cb", "cbb", "center", "chosen", "crow", "dg", "dodgson", "doge", "dragon",
            "drowning", "drunk", "ds", "elf", "ermg", "fa", "facepalm", "feelsgood",
            "fetch", "fine", "first", "flip", "fmr", "fuck", "gears", "ggg", "goodfellas"
        ]

        # Get unused templates for maximum variety
        unused_templates = [
            t for t in all_templates if t not in used_templates]
        if not unused_templates:
            unused_templates = all_templates  # Reset if all used

        # Programming-related concepts for variety memes
        variety_concepts = [
            ("Code works on my machine", "Doesn't work in production"),
            ("Spending 3 hours debugging", "Missing semicolon"),
            ("Frontend looking perfect", "Backend spaghetti code"),
            ("Writing documentation", "Future me will understand this"),
            ("New JavaScript framework", "Old JavaScript framework"),
            ("StackOverflow saving the day", "Problem solved in 5 minutes"),
            ("Planning to work 8 hours", "Actually productive for 2 hours"),
            ("Perfect commit message", "Fix stuff"),
            ("Clean code architecture", "It works, don't touch it"),
            ("Explaining code to junior", "Realizing your code sucks"),
            ("Refactoring legacy code", "Making it worse somehow"),
            ("Promising no bugs", "Finding 10 more bugs"),
            ("Using latest technology", "Maintaining old systems"),
            ("Morning coffee kicked in", "Afternoon crash"),
            ("Feature works perfectly", "User finds edge case"),
        ]

        # Create variety memes
        for i in range(count):
            try:
                template = unused_templates[i % len(unused_templates)]
                concept = variety_concepts[i % len(variety_concepts)]

                top_text, bottom_text = concept[0], concept[1]

                # Generate meme
                meme_url = self._create_memegen_url_legacy(
                    template, top_text, bottom_text)

                console.print(
                    f"[dim blue]🎨 Variety {i+1}: {template} - '{top_text}' / '{bottom_text}'[/dim blue]")

                async with httpx.AsyncClient(timeout=10.0) as client:
                    response = await client.get(meme_url)
                    if response.status_code == 200:
                        # Evaluate ALL variety memes with gpt-4o Vision
                        console.print(
                            f"[dim]🔍 Evaluating variety meme with gpt-4o Vision...[/dim]")
                        evaluation = await self._evaluate_meme_with_gpt4_vision(
                            meme_url, text, None
                        )

                        accepted = evaluation.get("accepted", True)
                        if not accepted:
                            console.print(
                                f"[yellow]🚫 Rejected variety meme {i+1}: {evaluation.get('reasoning', 'Low quality')}[/yellow]")
                            continue  # Skip this meme if rejected

                        console.print(
                            f"[green]✅ Variety meme accepted (score: {evaluation.get('score', 0.8):.2f})[/green]")

                        image_path = await self._download_and_save_image(
                            meme_url, f"variety_meme_{i}_{template}.jpg"
                        )

                        if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                            processed_path = await self._apply_meme_styling(image_path)

                            variety_visual = GeneratedVisual(
                                path=processed_path,
                                style=VisualStyle.MEME,
                                relevance_score=evaluation.get('score', 0.7),
                                description=f"Variety: {template}",
                                duration_hint=duration_each
                            )
                            variety_memes.append(variety_visual)
                            console.print(
                                f"[green]✅ Created variety meme {i+1}: {template}[/green]")

            except Exception as e:
                console.print(
                    f"[yellow]Variety meme {i+1} failed: {e}[/yellow]")
                continue

        return variety_memes

    async def _fetch_reddit_memes(self, text: str, count: int, duration_each: float) -> List[GeneratedVisual]:
        """Fetch programming memes from Reddit for variety"""
        reddit_memes: List[GeneratedVisual] = []

        # Extract programming-related keywords
        keywords = await self._extract_keywords_from_text(text)

        # Reddit programming subreddits
        subreddits = ['ProgrammerHumor',
                      'programmingmemes', 'memes', 'dankmemes']

        try:
            for i in range(count):
                # Use web search to find Reddit memes
                subreddit = subreddits[i % len(subreddits)]
                search_query = f"site:reddit.com/r/{subreddit} {' '.join(keywords[:3])}"

                # Get meme URLs using AI search
                meme_urls = await self._search_for_urls(search_query)

                if meme_urls:
                    for url in meme_urls[:2]:  # Try up to 2 URLs
                        try:
                            # Download and process Reddit meme
                            image_path = await self._download_and_save_image(
                                url, f"reddit_meme_{i}_{subreddit}.jpg"
                            )

                            if Path(image_path).exists() and Path(image_path).stat().st_size > 5000:
                                processed_path = await self._apply_meme_styling(image_path)

                                reddit_visual = GeneratedVisual(
                                    path=processed_path,
                                    style=VisualStyle.MEME,
                                    relevance_score=0.8,
                                    description=f"Reddit: r/{subreddit}",
                                    duration_hint=duration_each
                                )
                                reddit_memes.append(reddit_visual)
                                console.print(
                                    f"[green]✅ Fetched Reddit meme from r/{subreddit}[/green]")
                                break  # Success, move to next meme

                        except Exception as e:
                            console.print(
                                f"[yellow]Reddit meme download failed: {e}[/yellow]")
                            continue

                # If Reddit failed, create a simple fallback
                if len(reddit_memes) <= i:
                    fallback = await self._create_simple_custom_meme(keywords, i, duration_each)
                    if fallback:
                        reddit_memes.append(fallback)

        except Exception as e:
            console.print(f"[yellow]Reddit meme fetching failed: {e}[/yellow]")

        return reddit_memes

    def _generate_simple_varied_strategies(self, text: str, count: int):
        """Simple fallback for varied meme strategies"""
        strategies = []
        templates = ["drake", "gru", "fry", "buzz", "success", "both", "db", "cmm", "gb", "blb",
                     "dwight", "interesting", "awesome", "awkward", "afraid", "philosoraptor",
                     "clever", "insanity", "bihw", "fwp", "cbg", "roll_safe", "older", "chair",
                     "cheems", "disaster_girl", "bad", "astronaut", "bender", "captain"]

        concepts = ["work focus", "productivity", "distractions", "meetings", "deadlines",
                    "burnout", "automation", "AI coaching", "team management", "efficiency",
                    "stress relief", "work balance", "notifications", "multitasking", "flow state",
                    "deep work", "collaboration", "remote work", "tools", "optimization",
                    "debugging life", "workflow", "attention", "mindfulness", "growth",
                    "leadership", "innovation", "problem solving", "creativity", "results"]

        from .meme_strategy_engine import MemeStrategy
        import random

        for i in range(count):
            template = templates[i % len(templates)]
            concept = concepts[i % len(concepts)]

            # Simple meme text generation
            if template == "drake":
                top_text = f"Old way of {concept}"
                bottom_text = f"AI-optimized {concept}"
            elif template == "buzz":
                top_text = concept.title()
                bottom_text = f"{concept} everywhere"
            elif template == "fry":
                top_text = f"Not sure if {concept}"
                bottom_text = "Or just need better tools"
            else:
                top_text = f"When {concept} works perfectly"
                bottom_text = "Life is good"

            # Get panel count for template
            panel_count = 2 if template in ["drake", "db"] else 1

            # Create texts array based on panel count
            if panel_count == 2:
                texts = [top_text[:40], bottom_text[:40]]
            else:
                # For single panel memes, combine into one text
                texts = [f"{top_text[:40]} {bottom_text[:40]}".strip()[:40]]

            strategies.append(MemeStrategy(
                template=template,
                texts=texts,
                concept=concept,
                relevance_score=0.8,
                content_segment=text[:100],
                panel_count=panel_count
            ))

        return strategies

    async def _create_strategic_fallback_meme(self, strategy, index: int, duration: float) -> Optional[GeneratedVisual]:
        """Create fallback meme when strategic generation fails"""
        try:
            # Create simple fallback image with text overlay
            fallback_path = self.temp_dir / \
                f"fallback_meme_{index}_{strategy.template}.jpg"

            # Create a simple colored background
            from PIL import Image, ImageDraw, ImageFont

            # Create image
            img = Image.new('RGB', (800, 600), color=(44, 62, 80))
            draw = ImageDraw.Draw(img)

            # Try to get a font
            try:
                font = ImageFont.truetype("Arial", 48)
                small_font = ImageFont.truetype("Arial", 36)
            except OSError:
                font = ImageFont.load_default()
                small_font = ImageFont.load_default()

            # Draw meme text
            top_text = strategy.top_text.upper()
            bottom_text = strategy.bottom_text.upper()

            # Draw top text
            bbox = draw.textbbox((0, 0), top_text, font=font)
            text_width = bbox[2] - bbox[0]
            draw.text(((800 - text_width) // 2, 50),
                      top_text, fill='white', font=font)

            # Draw bottom text
            if bottom_text:
                bbox = draw.textbbox((0, 0), bottom_text, font=font)
                text_width = bbox[2] - bbox[0]
                draw.text(((800 - text_width) // 2, 500),
                          bottom_text, fill='white', font=font)

            # Draw template name
            template_text = f"Template: {strategy.template}"
            draw.text((10, 10), template_text, fill='yellow', font=small_font)

            # Save fallback image
            img.save(str(fallback_path), 'JPEG')

            return GeneratedVisual(
                path=str(fallback_path),
                style=VisualStyle.MEME,
                relevance_score=0.6,
                description=f"Fallback: {strategy.concept}",
                duration_hint=duration
            )

        except Exception as e:
            console.print(f"[red]Fallback meme creation failed: {e}[/red]")
            return None

    def _split_text_into_chunks(self, text: str, count: int) -> List[str]:
        """Split text into meaningful chunks for meme generation"""
        sentences = text.replace('\n', ' ').split('. ')
        if len(sentences) <= count:
            return sentences + [''] * (count - len(sentences))

        chunk_size = max(1, len(sentences) // count)
        chunks = []
        for i in range(0, len(sentences), chunk_size):
            chunk = '. '.join(sentences[i:i + chunk_size])
            chunks.append(chunk)

        return chunks[:count]

    async def _extract_keywords_from_text(self, text: str) -> List[str]:
        """Extract relevant keywords from text using simple NLP"""
        # Tech/work related keywords
        tech_keywords = [
            'javascript', 'python', 'react', 'code', 'programming', 'developer',
            'bug', 'error', 'api', 'database', 'server', 'frontend', 'backend',
            'ai', 'machine learning', 'algorithm', 'framework', 'library',
            'deployment', 'testing', 'debug', 'github', 'productivity',
            'work', 'deadline', 'meeting', 'project', 'team', 'management'
        ]

        text_lower = text.lower()
        found_keywords = [kw for kw in tech_keywords if kw in text_lower]

        # Add some common concepts
        if any(word in text_lower for word in ['time', 'fast', 'quick', 'speed']):
            found_keywords.append('efficiency')
        if any(word in text_lower for word in ['difficult', 'hard', 'complex']):
            found_keywords.append('complexity')
        if any(word in text_lower for word in ['simple', 'easy']):
            found_keywords.append('simplicity')

        return found_keywords[:10]

    async def _create_simple_custom_meme(self, keywords: List[str], index: int, duration: float) -> Optional[GeneratedVisual]:
        """Create a simple custom meme as fallback"""
        try:
            # Predefined meme combinations for common tech scenarios
            meme_options = [
                ("drake", "Complex solution", "Simple solution that works"),
                ("fry", "Not sure if feature", "Or bug"),
                ("both", "Good documentation", "Why not both?"),
                ("buzz", "Bugs", "Bugs everywhere"),
                ("pigeon", "Is this", "A feature?"),
                ("woman_yelling_at_cat", "Me explaining the bug",
                 "The code working fine"),
                ("expanding_brain", "Copy paste", "Understanding the code"),
                ("distracted_boyfriend", "New framework", "Stable old framework")
            ]

            # Select based on index for variety
            template, top_text, bottom_text = meme_options[index % len(
                meme_options)]

            # Customize based on keywords if available
            if keywords:
                if 'javascript' in keywords:
                    top_text = top_text.replace('bug', 'JS quirk')
                elif 'python' in keywords:
                    top_text = top_text.replace('Complex', 'Pythonic')
                elif 'ai' in keywords or 'machine learning' in keywords:
                    top_text = top_text.replace('solution', 'AI model')

            meme_url = self._create_memegen_url_legacy(
                template, top_text, bottom_text)

            # Download the meme
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(meme_url)
                if response.status_code == 200:
                    image_path = await self._download_and_save_image(
                        meme_url, f"simple_meme_{index}.jpg"
                    )

                    if Path(image_path).exists():
                        processed_path = await self._apply_meme_styling(image_path)
                        return GeneratedVisual(
                            path=processed_path,
                            style=VisualStyle.MEME,
                            relevance_score=0.7,
                            description=f"Simple: {top_text[:20]}...",
                            duration_hint=duration
                        )

        except Exception as e:
            console.print(f"[yellow]Simple meme creation failed: {e}[/yellow]")

        return None

    def cleanup(self) -> None:
        """Clean up temporary visual files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except Exception as e:
            console.print(
                f"[yellow]Warning: Could not clean up visual temp files: {e}[/yellow]")

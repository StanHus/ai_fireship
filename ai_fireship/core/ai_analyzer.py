"""
AI Content Analyzer using gpt-5 for intelligent markdown processing
"""

import asyncio
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import json
import re

from openai import AsyncOpenAI
from markdown_it import MarkdownIt
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import httpx

console = Console()


class SceneType(Enum):
    INTRO = "intro"
    EXPLANATION = "explanation"
    CODE_DEMO = "code_demo"
    COMPARISON = "comparison"
    CONCLUSION = "conclusion"
    TRANSITION = "transition"


@dataclass
class Scene:
    """Represents a video scene with AI-enhanced metadata"""
    content: str
    scene_type: SceneType
    keywords: List[str]
    emotional_tone: str  # "excited", "serious", "humorous", "dramatic"
    visual_style: str    # "code_focus", "meme_heavy", "diagram", "text_overlay"
    duration_hint: float  # AI-suggested duration in seconds
    meme_opportunity: float  # 0-1 score for meme insertion
    voice_emphasis: List[str]  # Words to emphasize in TTS
    transition_style: str  # "cut", "fade", "zoom", "slide"


class ContentAnalyzer:
    """Advanced content analysis using gpt-5 for scene planning"""

    def __init__(self, api_key: str, model: str = "gpt-5-2024-08-06"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self.md_parser = MarkdownIt()

    async def analyze_content(self, markdown_content: str) -> List[Scene]:
        """Analyze markdown content and return AI-enhanced scenes"""

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("🧠 AI analyzing content...", total=None)

            # Parse markdown structure
            raw_sections = self._parse_markdown_structure(markdown_content)

            # Use gpt-5 for intelligent scene analysis
            scenes = await self._ai_enhance_scenes(raw_sections)

            progress.update(task, description="✅ Content analysis complete")

        return scenes

    def _parse_markdown_structure(self, content: str) -> List[Dict[str, Any]]:
        """Parse markdown into structured sections"""
        tokens = self.md_parser.parse(content)
        sections = []
        current_section = {"content": "", "level": 0, "type": "text"}

        for token in tokens:
            if token.type == "heading_open":
                if current_section["content"].strip():
                    sections.append(current_section)
                current_section = {
                    "content": "",
                    "level": int(token.tag[1]),  # h1 -> 1, h2 -> 2, etc.
                    "type": "heading"
                }

            elif token.type == "inline":
                current_section["content"] += token.content + " "

            elif token.type == "fence":
                # Code block
                if current_section["content"].strip():
                    sections.append(current_section)

                sections.append({
                    "content": token.content,
                    "language": token.info or "text",
                    "type": "code",
                    "level": 0
                })
                current_section = {"content": "", "level": 0, "type": "text"}

            elif token.type == "paragraph_open":
                current_section["type"] = "paragraph"

        if current_section["content"].strip():
            sections.append(current_section)

        return sections

    async def _ai_enhance_scenes(self, raw_sections: List[Dict[str, Any]]) -> List[Scene]:
        """Use gpt-5 to enhance sections with scene metadata"""

        system_prompt = """You are an expert video content creator specializing in Fireship.io style videos. 
        Analyze the provided content sections and enhance them with video production metadata.
        
        For each section, determine:
        1. Scene type (intro/explanation/code_demo/comparison/conclusion/transition)
        2. Keywords for visual search/meme generation - EXTRACT SPECIFIC TECHNICAL TERMS, CONCEPTS, AND RELATABLE DEVELOPER EXPERIENCES
        3. Emotional tone (excited/serious/humorous/dramatic)
        4. Visual style (code_focus/meme_heavy/diagram/text_overlay)
        5. Duration hint in seconds (Fireship videos are fast-paced: 2-8s per scene)
        6. Meme opportunity score (0-1, BIAS HIGH for tech content - anything remotely funny, frustrating, or relatable should be 0.6+)
        7. Words to emphasize in voiceover
        8. Transition style (cut/fade/zoom/slide)
        
        KEYWORD EXTRACTION GUIDELINES:
        - Extract programming languages, frameworks, tools mentioned
        - Include workflow concepts (debugging, testing, deployment, etc.)
        - Identify pain points and developer experiences (bugs, deadlines, technical debt, etc.)
        - Find acronyms and tech jargon (API, SQL, JSON, etc.)
        - Look for emotional context (frustration, excitement, confusion)
        
        IMPORTANT: Be generous with meme scores! Content about work stress, technology problems, AI coaching, productivity struggles, developer life, etc. should have HIGH meme potential (0.7-0.9).
        
        Return JSON array with enhanced scene data. Be creative and match Fireship's energetic, meme-heavy style."""

        content_summary = "\n".join([
            f"Section {i}: {section['type']} - {section['content'][:100]}..."
            for i, section in enumerate(raw_sections)
        ])

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Analyze these content sections:\n\n{content_summary}"}
            ],
            response_format={"type": "json_object"}
        )

        try:
            response_content = response.choices[0].message.content
            # Debug output
            console.print(
                f"[dim]AI Response: {response_content[:200]}...[/dim]")

            ai_analysis = json.loads(response_content)
            scenes = []

            # Handle different response formats
            # Support both wrapped and direct array
            analysis_data = ai_analysis.get("scenes", ai_analysis)
            if not isinstance(analysis_data, list):
                raise ValueError("AI response is not a list of scenes")

            for i, section in enumerate(raw_sections):
                if i < len(analysis_data):
                    analysis = analysis_data[i]
                else:
                    # Use last analysis for extra sections
                    analysis = analysis_data[-1] if analysis_data else {}

                # Validate scene type
                scene_type_str = analysis.get("scene_type", "explanation")
                try:
                    scene_type = SceneType(scene_type_str)
                except ValueError:
                    scene_type = SceneType.EXPLANATION

                scene = Scene(
                    content=section["content"].strip(),
                    scene_type=scene_type,
                    keywords=analysis.get("keywords", []),
                    emotional_tone=analysis.get("emotional_tone", "excited"),
                    visual_style=analysis.get("visual_style", "text_overlay"),
                    duration_hint=float(analysis.get("duration_hint", 4.0)),
                    meme_opportunity=float(analysis.get(
                        "meme_opportunity", 0.5)),  # Higher default
                    voice_emphasis=analysis.get("voice_emphasis", []),
                    transition_style=analysis.get("transition_style", "cut")
                )
                scenes.append(scene)

            console.print(
                f"[green]✅ AI analysis successful: {len(scenes)} scenes[/green]")
            return scenes

        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            console.print(
                f"[yellow]⚠️  AI analysis parsing failed ({e}). Using enhanced fallback.[/yellow]")
            return self._create_fallback_scenes(raw_sections)

    def _create_fallback_scenes(self, raw_sections: List[Dict[str, Any]]) -> List[Scene]:
        """Create basic scenes if AI analysis fails"""
        scenes = []

        for section in raw_sections:
            # Basic keyword extraction
            keywords = self._extract_tech_keywords(section["content"])
            content = section["content"].lower()

            # Determine scene type based on content
            if section.get("level", 0) == 1:
                scene_type = SceneType.INTRO
            elif section["type"] == "code":
                scene_type = SceneType.CODE_DEMO
            else:
                scene_type = SceneType.EXPLANATION

            # Improved meme opportunity scoring
            meme_score = 0.3  # Base score

            # Boost for tech/work content
            meme_triggers = [
                "work", "stress", "noisy", "distract", "focus", "burn", "product",
                "error", "bug", "fail", "broke", "crash", "weird", "confus",
                "ai", "coach", "automat", "efficien", "optim", "perform",
                "slack", "meeting", "manage", "boss", "deadline", "crunch",
                "javascript", "python", "react", "code", "debug", "deploy"
            ]

            trigger_count = sum(
                1 for trigger in meme_triggers if trigger in content)
            meme_score += min(0.5, trigger_count * 0.1)  # Up to 0.5 bonus

            # Extra boost if multiple keywords found
            if len(keywords) > 2:
                meme_score += 0.2

            # Cap at reasonable maximum
            meme_score = min(0.8, meme_score)

            scene = Scene(
                content=section["content"].strip(),
                scene_type=scene_type,
                keywords=keywords,
                emotional_tone="excited",
                visual_style="meme_heavy" if meme_score > 0.6 else "text_overlay",
                duration_hint=5.0,  # Slightly longer for better memes
                meme_opportunity=meme_score,
                voice_emphasis=keywords[:3],  # Emphasize top keywords
                transition_style="cut"
            )
            scenes.append(scene)

        return scenes

    def _extract_tech_keywords(self, text: str) -> List[str]:
        """Extract technology-related keywords for meme/visual generation with context awareness"""
        tech_terms = {
            "javascript", "python", "react", "node", "typescript", "css", "html",
            "api", "database", "server", "frontend", "backend", "framework",
            "library", "component", "function", "variable", "error", "bug",
            "performance", "optimization", "security", "testing", "deployment",
            "docker", "kubernetes", "cloud", "aws", "github", "git", "npm",
            "webpack", "build", "compile", "debug", "async", "promise", "callback",
            "algorithm", "data structure", "array", "object", "string", "loop",
            "recursion", "memory", "cpu", "gpu", "machine learning", "ai",
            "neural network", "model", "training", "inference", "tensor"
        }
        
        # Additional concept keywords for better meme matching
        concept_terms = {
            "deadline", "production", "staging", "localhost", "stackoverflow",
            "documentation", "legacy code", "technical debt", "refactor",
            "code review", "pull request", "merge conflict", "unit test",
            "integration", "deployment", "rollback", "hotfix", "patch"
        }

        text_lower = text.lower()
        
        # Find exact tech terms
        found_keywords = [term for term in tech_terms if term in text_lower]
        
        # Find concept terms (can be multi-word)
        found_concepts = [term for term in concept_terms if term in text_lower]
        
        # Look for capitalized terms (likely important)
        capitalized = re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)*\b', text)
        
        # Extract programming language file extensions
        extensions = re.findall(r'\.(?:js|py|ts|jsx|tsx|java|cpp|c|rs|go|rb|php)\b', text_lower)
        ext_keywords = [ext[1:] for ext in extensions]  # Remove the dot
        
        # Combine and deduplicate
        all_keywords = list(set(
            found_keywords + 
            found_concepts + 
            [term.lower() for term in capitalized] + 
            ext_keywords
        ))
        
        # Prioritize by relevance (more specific terms first)
        return sorted(all_keywords, key=lambda x: len(x), reverse=True)[:10]

    async def suggest_background_music(self, scenes: List[Scene]) -> str:
        """AI suggests background music style based on content tone"""
        tone_summary = ", ".join(
            [scene.emotional_tone for scene in scenes[:5]])

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a video music director. Suggest background music style for a tech video."
                },
                {
                    "role": "user",
                    "content": f"Video has these emotional tones: {tone_summary}. Suggest music style."
                }
            ],
            max_tokens=100
        )

        return response.choices[0].message.content.strip()

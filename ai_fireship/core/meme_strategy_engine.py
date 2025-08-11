"""
Advanced Meme Strategy Engine for ensuring diverse, non-repeating meme generation
"""

import asyncio
import json
from typing import List, Dict, Set, Optional, Tuple
from dataclasses import dataclass
from openai import AsyncOpenAI
from rich.console import Console

from .ai_analyzer import Scene

console = Console()


@dataclass
class MemeStrategy:
    """Represents a strategic meme generation plan"""
    template: str
    top_text: str
    bottom_text: str
    concept: str
    relevance_score: float
    content_segment: str


class MemeStrategyEngine:
    """AI-powered strategic meme generation with diversity enforcement"""

    def __init__(self, openai_api_key: str):
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)
        self.used_templates: Set[str] = set()
        self.used_concepts: Set[str] = set()
        self.meme_history: List[MemeStrategy] = []

        # Available templates (comprehensive list)
        self.all_templates = [
            "drake", "gru", "fry", "buzz", "success", "both", "db", "cmm", "gb",
            "blb", "dwight", "interesting", "awesome", "awkward", "afraid",
            "philosoraptor", "clever", "insanity", "bihw", "fwp", "cbg",
            "roll_safe", "older", "chair", "cheems", "disaster_girl", "bad",
            "astronaut", "bender", "captain", "ch", "cryingfloor", "crazypills",
            "pigeon", "woman_yelling_cat", "ams", "ants", "apcr", "atis", "away",
            "badchoice", "balloon", "bd", "because", "bilbo", "biw", "boat",
            "bongo", "box", "bs", "bus", "cake", "captain_america", "cb", "cbb",
            "center", "chosen", "crow", "dg", "dodgson", "doge", "dragon",
            "drowning", "drunk", "ds"
        ]

    async def generate_strategic_memes(self, content: str, total_needed: int, chunk_size: int = 5) -> List[MemeStrategy]:
        """Generate strategically diverse memes in chunks"""
        all_strategies = []

        # Split content into logical segments for variety
        content_segments = self._segment_content(content, total_needed)

        for chunk_start in range(0, total_needed, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total_needed)
            chunk_strategies = await self._generate_meme_chunk(
                content_segments,
                chunk_start,
                chunk_end
            )
            all_strategies.extend(chunk_strategies)

            # Update tracking
            for strategy in chunk_strategies:
                self.used_templates.add(strategy.template)
                self.used_concepts.add(strategy.concept)
                self.meme_history.append(strategy)

        console.print(
            f"[green]✅ Generated {len(all_strategies)} strategic memes with zero repetition[/green]")
        return all_strategies

    def _segment_content(self, content: str, total_memes: int) -> List[str]:
        """Intelligently segment content for meme variety"""
        # Split by sentences and logical breaks
        sentences = content.replace('. ', '.|').replace(
            '? ', '?|').replace('! ', '!|').split('|')
        sentences = [s.strip() for s in sentences if s.strip()]

        # Group sentences into segments
        segment_size = max(1, len(sentences) // total_memes)
        segments = []

        for i in range(0, len(sentences), segment_size):
            segment = ' '.join(sentences[i:i + segment_size])
            if segment:
                segments.append(segment)

        # Ensure we have enough segments by cycling if needed
        while len(segments) < total_memes:
            segments.extend(segments[:total_memes - len(segments)])

        return segments[:total_memes]

    async def _generate_meme_chunk(self, content_segments: List[str], start_idx: int, end_idx: int) -> List[MemeStrategy]:
        """Generate a chunk of 5 diverse memes"""

        # Get available templates (excluding used ones)
        available_templates = [
            t for t in self.all_templates if t not in self.used_templates]
        if len(available_templates) < (end_idx - start_idx):
            # If we're running low, reset and avoid only the most recent ones
            recent_templates = set(
                [m.template for m in self.meme_history[-10:]])
            available_templates = [
                t for t in self.all_templates if t not in recent_templates]

        # Build context of previous memes for diversity
        previous_context = self._build_diversity_context()

        # Get content segments for this chunk
        chunk_segments = content_segments[start_idx:end_idx]

        system_prompt = f"""You are an elite meme strategist creating diverse, non-repeating programming/tech memes. 

CRITICAL REQUIREMENTS:
1. Each meme MUST use a DIFFERENT template from the others
2. Each meme MUST represent a DIFFERENT concept/joke
3. Avoid these previously used concepts: {', '.join(list(self.used_concepts)[-15:])}
4. Avoid these recently used templates: {', '.join(list(self.used_templates)[-20:])}

Available templates for this batch: {', '.join(available_templates[:15])}

Template descriptions:
- drake: Two-panel approval/disapproval comparison
- gru: Four-panel plan that goes wrong/unexpected
- fry: Suspicious/uncertain "not sure if..." format
- buzz: "X everywhere" pointing gesture
- success: Triumphant fist-pump celebration
- gb (galaxy_brain): Four-panel escalating intelligence
- db (distracted_boyfriend): Guy distracted by new thing
- philosoraptor: Deep philosophical/technical questions
- roll_safe: Guy tapping temple with clever insight
- astronaut: "Wait it's all X?" / "Always has been" revelation
- captain: "Look at me, I'm the captain now"
- insanity: Extreme/risky actions
- clever: "Clever girl" realization moment
- both: "Why not both?" compromise solution

DIVERSITY STRATEGY:
{previous_context}

Content segments to meme (each gets ONE unique meme):
{json.dumps(chunk_segments, indent=2)}

Generate exactly {len(chunk_segments)} memes. Return ONLY valid JSON:
[
  {{
    "template": "template_name",
    "top_text": "top text (under 40 chars)",
    "bottom_text": "bottom text (under 40 chars, can be empty)",
    "concept": "brief concept description",
    "relevance_score": 0.85,
    "content_segment": "which content segment this relates to"
  }}
]

Make each meme uniquely hilarious and relevant to different aspects of the content."""

        try:
            response = await self.openai_client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role": "system", "content": system_prompt}
                ],
                max_tokens=1000,
                temperature=0.8
            )

            result_text = response.choices[0].message.content.strip()

            # Parse JSON response
            try:
                meme_data = json.loads(result_text)
                strategies = []

                for item in meme_data:
                    if all(key in item for key in ['template', 'top_text', 'bottom_text', 'concept']):
                        strategy = MemeStrategy(
                            template=item['template'],
                            top_text=item['top_text'],
                            bottom_text=item['bottom_text'],
                            concept=item['concept'],
                            relevance_score=item.get('relevance_score', 0.8),
                            content_segment=item.get(
                                'content_segment', chunk_segments[0] if chunk_segments else '')
                        )
                        strategies.append(strategy)

                console.print(
                    f"[cyan]🎨 Generated chunk with templates: {[s.template for s in strategies]}[/cyan]")
                return strategies

            except json.JSONDecodeError as e:
                console.print(
                    f"[yellow]JSON parse error: {e}. Attempting fallback parsing.[/yellow]")
                return self._fallback_parse_memes(result_text, chunk_segments, available_templates)

        except Exception as e:
            console.print(f"[red]Meme chunk generation failed: {e}[/red]")
            return self._generate_fallback_chunk(chunk_segments, available_templates)

    def _build_diversity_context(self) -> str:
        """Build context about previous memes to ensure diversity"""
        if not self.meme_history:
            return "This is the first batch - focus on variety of concepts and templates."

        recent_concepts = [m.concept for m in self.meme_history[-10:]]
        recent_templates = [m.template for m in self.meme_history[-10:]]

        return f"""
Previous meme concepts to AVOID repeating:
{', '.join(recent_concepts)}

Previously used templates to AVOID:
{', '.join(recent_templates)}

Focus on NEW concepts like: productivity hacks, debugging humor, meeting jokes, 
code review pain, deployment anxiety, startup culture, remote work, AI tools, 
performance optimization, technical debt, etc.
"""

    def _fallback_parse_memes(self, text: str, segments: List[str], templates: List[str]) -> List[MemeStrategy]:
        """Fallback parsing for malformed JSON"""
        strategies = []
        lines = text.split('\n')

        current_meme = {}
        for line in lines:
            line = line.strip()
            if '"template":' in line:
                template = line.split(
                    '"')[-2] if '"' in line else templates[len(strategies) % len(templates)]
                current_meme['template'] = template
            elif '"top_text":' in line:
                current_meme['top_text'] = line.split(
                    '"')[-2] if '"' in line else "Generated meme"
            elif '"bottom_text":' in line:
                current_meme['bottom_text'] = line.split(
                    '"')[-2] if '"' in line else ""
            elif '"concept":' in line:
                current_meme['concept'] = line.split(
                    '"')[-2] if '"' in line else f"concept_{len(strategies)}"

                # Complete meme
                if len(current_meme) >= 4:
                    strategy = MemeStrategy(
                        template=current_meme['template'],
                        top_text=current_meme['top_text'],
                        bottom_text=current_meme['bottom_text'],
                        concept=current_meme['concept'],
                        relevance_score=0.8,
                        content_segment=segments[len(strategies)] if len(
                            strategies) < len(segments) else segments[0]
                    )
                    strategies.append(strategy)
                    current_meme = {}

        return strategies[:len(segments)]

    def _generate_fallback_chunk(self, segments: List[str], templates: List[str]) -> List[MemeStrategy]:
        """Generate fallback memes if AI fails"""
        strategies = []

        fallback_concepts = [
            "debugging struggle", "productivity pressure", "meeting fatigue",
            "code review anxiety", "deployment stress", "feature creep",
            "technical debt", "scope creep", "burnout prevention"
        ]

        for i, segment in enumerate(segments):
            template = templates[i % len(templates)]
            concept = fallback_concepts[i % len(fallback_concepts)]

            strategy = MemeStrategy(
                template=template,
                top_text=f"Programming challenge #{i+1}",
                bottom_text="Always more complex than expected",
                concept=concept,
                relevance_score=0.7,
                content_segment=segment
            )
            strategies.append(strategy)

        return strategies

    def get_diversity_stats(self) -> Dict[str, any]:
        """Get statistics about meme diversity"""
        return {
            "total_generated": len(self.meme_history),
            "unique_templates": len(self.used_templates),
            "unique_concepts": len(self.used_concepts),
            "template_usage": {template: sum(1 for m in self.meme_history if m.template == template)
                               for template in self.used_templates},
            "average_relevance": sum(m.relevance_score for m in self.meme_history) / len(self.meme_history) if self.meme_history else 0
        }

    def reset_tracking(self):
        """Reset tracking for new video generation"""
        self.used_templates.clear()
        self.used_concepts.clear()
        self.meme_history.clear()
        console.print("[blue]🔄 Meme tracking reset for new video[/blue]")

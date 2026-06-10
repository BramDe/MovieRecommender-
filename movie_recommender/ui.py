from __future__ import annotations

from html import escape

import gradio as gr

from .service import MovieRecommendationService


# Custom styling for the Gradio interface so the app has a cinematic look.
CSS = """
:root {
  --bg: linear-gradient(135deg, #081120 0%, #0f1d33 45%, #191b2a 100%);
  --panel: rgba(12, 18, 31, 0.8);
  --border: rgba(255, 255, 255, 0.12);
  --text: #f2f5f7;
  --muted: #a8b3c7;
  --accent: #7dd3fc;
}

body, .gradio-container {
  background: var(--bg) !important;
  color: var(--text) !important;
}

.hero {
  padding: 1.5rem;
  border: 1px solid var(--border);
  border-radius: 24px;
  background: rgba(8, 15, 28, 0.72);
  box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
}

.movie-card {
  display: grid;
  grid-template-columns: 128px 1fr;
  gap: 1rem;
  padding: 1rem;
  margin-bottom: 1rem;
  border: 1px solid var(--border);
  border-radius: 20px;
  background: var(--panel);
}

.movie-card img {
  width: 128px;
  border-radius: 16px;
  object-fit: cover;
}

.movie-meta {
  color: var(--muted);
  font-size: 0.92rem;
  margin-bottom: 0.6rem;
}

.movie-score {
  color: var(--accent);
  font-weight: 600;
}
"""


# Render one recommendation card with poster, metadata, and overview text.
def _render_card(row) -> str:
    poster = f'<img src="{escape(row.poster_url)}" alt="{escape(row.title)} poster"/>' if row.poster_url else '<div style="width:128px;height:192px;border-radius:16px;background:linear-gradient(180deg,#1f2937,#0f172a);display:flex;align-items:center;justify-content:center;color:#a8b3c7;font-size:.8rem;">No poster</div>'
    return f"""
    <div class="movie-card">
      {poster}
      <div>
        <div class="movie-meta">{escape(row.release_year)} · Rating {row.rating:.1f} · Popularity {row.popularity:.1f}</div>
        <h3 style="margin:0 0 .5rem 0;">{escape(row.title)}</h3>
        <p style="margin:0 0 .75rem 0;line-height:1.5;color:#d7deea;">{escape(row.overview)}</p>
        <div class="movie-score">Similarity {row.similarity:.3f}</div>
      </div>
    </div>
    """


  # Build the interactive Gradio app around the recommendation service.
def build_app(service: MovieRecommendationService) -> gr.Blocks:
    # Run a query and convert the ranked results into HTML cards.
    def recommend(query: str) -> str:
        results = service.recommend(query, top_k=5)
        if not results:
            return "<div class='movie-card'><div><h3 style='margin:0;'>No results</h3><p style='margin:0;color:#a8b3c7;'>Try adding more detail about the tone, genre, or plot.</p></div></div>"
        return "".join(_render_card(row) for row in results)

    with gr.Blocks(css=CSS, title="Movie Mind - Semantic Recommender") as demo:
      # Main hero section with title, prompt box, and example prompts.
        with gr.Column(elem_classes=["hero"]):
            gr.Markdown(
                "# Movie Mind\n"
                "Describe a plot, mood, theme, or character setup and get the five closest semantic matches from the TMDB movie catalog."
            )
            query = gr.Textbox(
                label="Describe the movie you want",
                placeholder="A lonely astronaut stranded in space trying to save humanity.",
                lines=3,
            )
            button = gr.Button("Recommend movies", variant="primary")
            output = gr.HTML()
            gr.Examples(
                examples=[
                    "A dark psychological thriller where reality slowly breaks apart.",
                    "A heartwarming story about friendship and time travel.",
                    "An underdog sports drama with a surprising amount of humor.",
                ],
                inputs=query,
            )

          # Wire the button and Enter key to the same recommendation handler.
        button.click(recommend, inputs=query, outputs=output)
        query.submit(recommend, inputs=query, outputs=output)
    return demo

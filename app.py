"""
Tropical Authority Map — Topical Mapping Engine

Production Streamlit application for automated SEO topical authority
mapping, cluster analysis, and content strategy generation.

Powered by Google Gemini AI, Plotly, and NetworkX.
"""

import streamlit as st
import google.generativeai as genai
import plotly.graph_objects as go
import networkx as nx
import requests
import json
import os
import pathlib
from typing import Optional
from dotenv import load_dotenv

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
# Resolve .env relative to this script so it loads regardless of cwd
_ENV_PATH = pathlib.Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_AI_STUDIO_API_KEY") or ""
SERP_API_KEY = os.getenv("SERP_API_KEY") or os.getenv("SEO_DATA_API_KEY") or ""
MODEL_NAME = "gemini-2.0-flash"

# Muted professional palette — one accent, no rainbow
NODE_COLORS = [
    "#3b82f6", "#8b5cf6", "#06b6d4", "#10b981",
    "#f59e0b", "#ef4444", "#ec4899", "#6366f1",
]

# ──────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Topical Authority Map",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Theme — clean zinc/slate monochrome with blue accent
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg:      #09090b;
    --surface: #18181b;
    --card:    #1c1c21;
    --border:  #2e2e35;
    --accent:  #3b82f6;
    --text:    #fafafa;
    --text-2:  #a1a1aa;
    --text-3:  #71717a;
    --green:   #22c55e;
    --amber:   #eab308;
    --red:     #ef4444;
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.stApp {
    background: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Sidebar ──────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* ── All inputs, selects, textareas ──────────────── */
input, textarea, select,
.stTextInput input,
.stTextArea textarea,
.stSelectbox select,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-baseweb="select"] div {
    background-color: var(--bg) !important;
    background: var(--bg) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    caret-color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
}
input::placeholder, textarea::placeholder {
    color: var(--text-3) !important;
    -webkit-text-fill-color: var(--text-3) !important;
    opacity: 1 !important;
}
/* BaseWeb input wrapper */
[data-baseweb="base-input"] {
    background-color: var(--bg) !important;
}
[data-baseweb="input"] {
    background-color: var(--bg) !important;
    border-color: var(--border) !important;
}

/* ── Buttons ──────────────────────────────────────── */
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: .55rem 1.2rem !important;
    font-weight: 600 !important;
    font-size: .85rem !important;
    font-family: 'Inter', sans-serif !important;
    letter-spacing: .2px !important;
    transition: opacity .2s ease !important;
}
.stButton > button:hover {
    opacity: .88 !important;
}

/* ── Tabs ─────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0 !important;
    border-bottom: 1px solid var(--border) !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    color: var(--text-3) !important;
    padding: .6rem 1.2rem !important;
    font-size: .85rem !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    color: var(--text) !important;
    border-bottom-color: var(--accent) !important;
    background: transparent !important;
}

/* ── Expanders ────────────────────────────────────── */
.stExpander {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

/* ── Metrics ──────────────────────────────────────── */
div[data-testid="stMetric"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: .75rem !important;
}

/* ── Custom components ────────────────────────────── */
.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem 1rem;
    text-align: center;
}
.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.2;
}
.kpi-label {
    font-size: .75rem;
    font-weight: 500;
    color: var(--text-3);
    text-transform: uppercase;
    letter-spacing: .8px;
    margin-top: .35rem;
}
.tag {
    display: inline-block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: .2rem .55rem;
    margin: .1rem .15rem;
    font-size: .75rem;
    color: var(--text-2);
}
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}
.dot-green  { background: var(--green); }
.dot-amber  { background: var(--amber); }
.dot-red    { background: var(--red);   }

h1, h2, h3, h4, h5 {
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
}
p, li, span, div {
    font-family: 'Inter', sans-serif !important;
}

.section-label {
    font-size: .7rem;
    font-weight: 600;
    color: var(--text-3);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: .5rem;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Gemini API
# ──────────────────────────────────────────────────────────────
def generate_topical_map(
    seed: str, n_pillars: int = 5, n_clusters: int = 4
) -> Optional[dict]:
    if not GEMINI_API_KEY:
        st.error("GEMINI_API_KEY is not configured. Add it to your .env file.")
        return None

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(
        MODEL_NAME,
        generation_config={"response_mime_type": "application/json", "temperature": 0.7},
    )

    prompt = f"""You are an SEO strategist specialising in topical authority architecture.

Given the seed topic "{seed}", generate a topical authority map.

Generate exactly {n_pillars} pillar topics, each with exactly {n_clusters} supporting
cluster articles. Include cross-linking opportunities between clusters of different pillars.

Return valid JSON with this structure:

{{
  "seed_topic": "{seed}",
  "niche_summary": "2-3 sentence overview of the niche and its search landscape",
  "pillars": [
    {{
      "id": "p1",
      "title": "Pillar Page Title",
      "slug": "url-friendly-slug",
      "description": "What this pillar covers (1-2 sentences)",
      "search_intent": "informational|commercial|transactional|navigational",
      "content_type": "ultimate-guide|pillar-page|resource-hub|comparison",
      "estimated_volume": 5000,
      "difficulty": 55,
      "priority": "high|medium|low",
      "clusters": [
        {{
          "id": "c1_1",
          "title": "Cluster Article Title",
          "slug": "url-friendly-slug",
          "description": "Brief description",
          "search_intent": "informational|commercial|transactional",
          "content_type": "how-to|listicle|guide|review|comparison|case-study",
          "estimated_volume": 1200,
          "difficulty": 30,
          "priority": "high|medium|low",
          "target_keywords": ["primary keyword", "secondary kw", "long-tail kw"]
        }}
      ]
    }}
  ],
  "cross_links": [
    {{
      "from_id": "c1_1",
      "to_id": "c2_3",
      "anchor_suggestion": "anchor text",
      "reason": "brief reason"
    }}
  ]
}}

Rules:
- Unique IDs: p1..pN for pillars, cX_Y for clusters (X=pillar number).
- Realistic estimated volumes for the niche.
- Difficulty 1-100.
- Cross-links must connect clusters from different pillars.
- At least {n_pillars * 2} cross-links.
- Keywords should be realistic long-tail variations."""

    try:
        resp = model.generate_content(prompt)
        text = resp.text.strip()

        if "```json" in text:
            text = text.split("```json", 1)[1].rsplit("```", 1)[0]
        elif "```" in text:
            text = text.split("```", 1)[1].rsplit("```", 1)[0]

        return json.loads(text.strip())

    except json.JSONDecodeError as exc:
        st.error(f"Failed to parse AI response: {exc}")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


# ──────────────────────────────────────────────────────────────
# SERP enrichment (optional)
# ──────────────────────────────────────────────────────────────
def fetch_serp_data(keyword: str) -> dict:
    if not SERP_API_KEY:
        return {}
    try:
        r = requests.get(
            "https://api.valueserp.com/search",
            params={"api_key": SERP_API_KEY, "q": keyword, "num": 5},
            timeout=10,
        )
        if r.ok:
            return r.json()
    except Exception:
        pass
    return {}


# ──────────────────────────────────────────────────────────────
# Graph engine
# ──────────────────────────────────────────────────────────────
def build_graph(data: dict) -> nx.Graph:
    G = nx.Graph()
    seed = data.get("seed_topic", "Seed Topic")

    G.add_node("seed", label=seed, node_type="seed", color="#fafafa", size=44)

    for idx, pillar in enumerate(data.get("pillars", [])):
        pid = pillar["id"]
        color = NODE_COLORS[idx % len(NODE_COLORS)]
        G.add_node(pid, label=pillar["title"], node_type="pillar",
                   color=color, size=26, meta=pillar)
        G.add_edge("seed", pid, etype="hub")

        for cl in pillar.get("clusters", []):
            cid = cl["id"]
            G.add_node(cid, label=cl["title"], node_type="cluster",
                       color=color, size=12, meta=cl)
            G.add_edge(pid, cid, etype="spoke")

    for lnk in data.get("cross_links", []):
        src, tgt = lnk.get("from_id", ""), lnk.get("to_id", "")
        if G.has_node(src) and G.has_node(tgt):
            G.add_edge(src, tgt, etype="cross")

    return G


# ──────────────────────────────────────────────────────────────
# Plotly visualisation
# ──────────────────────────────────────────────────────────────
def plot_map(G: nx.Graph) -> go.Figure:
    pos = nx.spring_layout(G, k=2.8, iterations=80, seed=42)

    struct_x, struct_y = [], []
    cross_x, cross_y = [], []
    for u, v, d in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        bx = cross_x if d.get("etype") == "cross" else struct_x
        by = cross_y if d.get("etype") == "cross" else struct_y
        bx.extend([x0, x1, None])
        by.extend([y0, y1, None])

    traces = []
    if struct_x:
        traces.append(go.Scatter(
            x=struct_x, y=struct_y, mode="lines",
            line=dict(width=1, color="rgba(63,63,70,.6)"),
            hoverinfo="none", showlegend=False,
        ))
    if cross_x:
        traces.append(go.Scatter(
            x=cross_x, y=cross_y, mode="lines",
            line=dict(width=.7, color="rgba(59,130,246,.18)", dash="dot"),
            hoverinfo="none", showlegend=False,
        ))

    for ntype, legend, symbol in [
        ("seed", "Seed", "diamond"),
        ("pillar", "Pillar", "circle"),
        ("cluster", "Cluster", "circle"),
    ]:
        nodes = [(n, d) for n, d in G.nodes(data=True) if d.get("node_type") == ntype]
        if not nodes:
            continue

        xs = [pos[n][0] for n, _ in nodes]
        ys = [pos[n][1] for n, _ in nodes]
        colors = [d["color"] for _, d in nodes]
        sizes = [d["size"] for _, d in nodes]
        labels = [d["label"] for _, d in nodes]

        hovers = []
        for _, d in nodes:
            parts = [f"<b>{d['label']}</b>"]
            m = d.get("meta", {})
            if m.get("description"):
                parts.append(m["description"][:140])
            if m.get("search_intent"):
                parts.append(f"Intent: {m['search_intent']}")
            if m.get("estimated_volume"):
                parts.append(f"Volume: {m['estimated_volume']:,}/mo")
            if m.get("difficulty"):
                parts.append(f"Difficulty: {m['difficulty']}/100")
            hovers.append("<br>".join(parts))

        show_text = ntype in ("seed", "pillar")
        traces.append(go.Scatter(
            x=xs, y=ys,
            mode="markers+text" if show_text else "markers",
            marker=dict(
                size=sizes, color=colors, symbol=symbol,
                line=dict(width=1.5, color="#09090b"), opacity=.9,
            ),
            text=labels if show_text else None,
            textposition="top center",
            textfont=dict(size=9, color="#a1a1aa", family="Inter"),
            hovertext=hovers, hoverinfo="text",
            name=legend, showlegend=True,
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#09090b",
        plot_bgcolor="#09090b",
        font=dict(family="Inter", color="#a1a1aa", size=11),
        legend=dict(
            x=0.01, y=0.99, bgcolor="rgba(24,24,27,.92)",
            bordercolor="#2e2e35", borderwidth=1, font_size=11,
        ),
        margin=dict(l=0, r=0, t=8, b=0),
        height=600,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        hoverlabel=dict(
            bgcolor="#1c1c21", bordercolor="#2e2e35",
            font_size=12, font_family="Inter",
        ),
        dragmode="pan",
    )
    return fig


# ──────────────────────────────────────────────────────────────
# UI helpers
# ──────────────────────────────────────────────────────────────
def kpi(label: str, value):
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def landing():
    st.markdown("")
    st.markdown("## Topical Authority Map")
    st.markdown(
        '<p style="color:#71717a; font-size:.95rem; max-width:540px; margin-bottom:2rem;">'
        "Enter a seed topic in the sidebar to generate a structured topical authority map. "
        "The engine analyses your niche, identifies pillar and cluster content opportunities, "
        "and builds an internal linking architecture."
        "</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    items = [
        ("Cluster Generation",
         "Generates pillar-cluster content architecture using Gemini, "
         "with intent classification and keyword targeting."),
        ("Authority Mapping",
         "Visualises topic relationships as an interactive network graph "
         "with cross-link opportunities between content silos."),
        ("Content Prioritisation",
         "Ranks every topic by opportunity score — volume relative to "
         "difficulty — to build a data-driven publishing roadmap."),
    ]
    for col, (title, desc) in zip([c1, c2, c3], items):
        with col:
            st.markdown(
                f'<div class="kpi-card" style="text-align:left; padding:1.5rem;">'
                f'<div style="font-size:.9rem; font-weight:600; color:#fafafa; '
                f'margin-bottom:.4rem;">{title}</div>'
                f'<div style="font-size:.82rem; color:#71717a; line-height:1.5;">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def results(data: dict):
    G = build_graph(data)
    pillars = data.get("pillars", [])
    total_clusters = sum(len(p.get("clusters", [])) for p in pillars)
    cross_links = len(data.get("cross_links", []))
    total_vol = sum(p.get("estimated_volume", 0) for p in pillars) + sum(
        c.get("estimated_volume", 0) for p in pillars for c in p.get("clusters", [])
    )

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Pillars", len(pillars))
    with k2:
        kpi("Clusters", total_clusters)
    with k3:
        kpi("Cross-links", cross_links)
    with k4:
        kpi("Est. Volume", f"{total_vol:,}")

    st.markdown("")

    # Tabs — clean text labels, no emoji
    tab_map, tab_cl, tab_str, tab_exp = st.tabs(
        ["Authority Map", "Cluster Breakdown", "Content Strategy", "Export"]
    )

    # ── Map ───────────────────────────────────────────────
    with tab_map:
        st.markdown(f"#### {data.get('seed_topic', '')}")
        if data.get("niche_summary"):
            st.markdown(
                f'<p style="color:#71717a; font-size:.85rem; margin-bottom:1rem;">'
                f'{data["niche_summary"]}</p>',
                unsafe_allow_html=True,
            )
        fig = plot_map(G)
        st.plotly_chart(fig, use_container_width=True,
                        config={"scrollZoom": True, "displayModeBar": True})

    # ── Clusters ──────────────────────────────────────────
    with tab_cl:
        for idx, pillar in enumerate(pillars):
            color = NODE_COLORS[idx % len(NODE_COLORS)]
            n_cl = len(pillar.get("clusters", []))
            with st.expander(
                f"{pillar['title']}  /  {n_cl} articles",
                expanded=(idx == 0),
            ):
                pc1, pc2 = st.columns([2.5, 1])
                with pc1:
                    st.markdown(f"**{pillar.get('description', '')}**")
                    st.caption(
                        f"Intent: {pillar.get('search_intent','—')}  ·  "
                        f"Format: {pillar.get('content_type','—')}  ·  "
                        f"Priority: {pillar.get('priority','—')}"
                    )
                with pc2:
                    vol = pillar.get("estimated_volume", 0)
                    diff = pillar.get("difficulty", 0)
                    st.metric("Volume", f"{vol:,}/mo")
                    st.progress(min(diff, 100), text=f"Difficulty {diff}/100")

                st.markdown("---")
                for cl in pillar.get("clusters", []):
                    cc1, cc2 = st.columns([3, 1])
                    with cc1:
                        st.markdown(f"**{cl['title']}**")
                        st.caption(
                            f"{cl.get('description', '')}  \n"
                            f"Intent: {cl.get('search_intent', '')}  ·  "
                            f"Format: {cl.get('content_type', '')}"
                        )
                        kws = cl.get("target_keywords", [])
                        if kws:
                            tags = " ".join(
                                f'<span class="tag">{k}</span>' for k in kws
                            )
                            st.markdown(tags, unsafe_allow_html=True)
                    with cc2:
                        cv = cl.get("estimated_volume", 0)
                        cd = cl.get("difficulty", 0)
                        st.caption(
                            f"Vol: {cv:,}/mo  ·  Diff: {cd}  ·  "
                            f"Priority: {cl.get('priority', '—')}"
                        )

    # ── Strategy ──────────────────────────────────────────
    with tab_str:
        st.markdown("#### Content Prioritisation")
        st.markdown(
            '<p style="color:#71717a; font-size:.85rem; margin-bottom:1rem;">'
            "Topics ranked by opportunity score (volume / difficulty). "
            "Higher scores indicate easier wins with meaningful traffic potential."
            "</p>",
            unsafe_allow_html=True,
        )

        rows = []
        for pillar in pillars:
            vol = pillar.get("estimated_volume", 0)
            diff = max(pillar.get("difficulty", 1), 1)
            rows.append(dict(
                title=pillar["title"], kind="Pillar",
                intent=pillar.get("search_intent", ""),
                fmt=pillar.get("content_type", ""),
                vol=vol, diff=diff,
                opp=round(vol / diff, 1),
                pri=pillar.get("priority", "medium"),
            ))
            for cl in pillar.get("clusters", []):
                cv = cl.get("estimated_volume", 0)
                cd = max(cl.get("difficulty", 1), 1)
                rows.append(dict(
                    title=cl["title"], kind="Cluster",
                    intent=cl.get("search_intent", ""),
                    fmt=cl.get("content_type", ""),
                    vol=cv, diff=cd,
                    opp=round(cv / cd, 1),
                    pri=cl.get("priority", "medium"),
                ))

        rows.sort(key=lambda r: r["opp"], reverse=True)

        # Scatter — clean, no annotations with emoji
        fig_s = go.Figure()
        for r in rows:
            mc = "#3b82f6" if r["kind"] == "Pillar" else "#71717a"
            ms = 16 if r["kind"] == "Pillar" else 8
            fig_s.add_trace(go.Scatter(
                x=[r["diff"]], y=[r["vol"]],
                mode="markers",
                marker=dict(size=ms, color=mc, opacity=.7,
                            line=dict(width=1, color="#09090b")),
                hovertext=(
                    f"<b>{r['title']}</b><br>"
                    f"Volume: {r['vol']:,}<br>"
                    f"Difficulty: {r['diff']}<br>"
                    f"Opportunity: {r['opp']}"
                ),
                hoverinfo="text",
                showlegend=False,
            ))
        max_vol = max((r["vol"] for r in rows), default=1)
        fig_s.add_annotation(x=20, y=max_vol * .92, text="Quick wins",
                             showarrow=False,
                             font=dict(size=11, color="#3b82f6"))
        fig_s.add_annotation(x=80, y=max_vol * .92, text="High effort",
                             showarrow=False,
                             font=dict(size=11, color="#71717a"))
        fig_s.update_layout(
            template="plotly_dark",
            paper_bgcolor="#09090b", plot_bgcolor="#18181b",
            xaxis=dict(title="Difficulty", gridcolor="#2e2e35",
                       title_font=dict(size=12, color="#71717a")),
            yaxis=dict(title="Search Volume", gridcolor="#2e2e35",
                       title_font=dict(size=12, color="#71717a")),
            height=380, margin=dict(l=55, r=20, t=20, b=45),
            font=dict(family="Inter", color="#a1a1aa"),
        )
        st.plotly_chart(fig_s, use_container_width=True)

        # Ranked table
        st.markdown(
            '<div class="section-label" style="margin-top:1.5rem;">Ranked queue</div>',
            unsafe_allow_html=True,
        )

        table_md = "| # | Topic | Type | Intent | Volume | Diff | Opp. |\n"
        table_md += "|--:|-------|------|--------|-------:|-----:|-----:|\n"
        for rank, r in enumerate(rows[:25], 1):
            table_md += (
                f"| {rank} | {r['title']} | {r['kind']} | "
                f"{r['intent']} | {r['vol']:,} | {r['diff']} | "
                f"**{r['opp']}** |\n"
            )
        st.markdown(table_md)

    # ── Export ────────────────────────────────────────────
    with tab_exp:
        st.markdown("#### Export")
        fname = data.get("seed_topic", "export").replace(" ", "_").lower()
        st.download_button(
            "Download JSON",
            data=json.dumps(data, indent=2, ensure_ascii=False),
            file_name=f"topical_map_{fname}.json",
            mime="application/json",
            use_container_width=True,
        )
        with st.expander("Raw JSON"):
            st.json(data)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    with st.sidebar:
        st.markdown("#### Topical Authority Map")
        st.caption("v1.0")
        st.markdown("---")

        seed = st.text_input(
            "Seed topic",
            placeholder="e.g. Indoor Gardening",
            help="The core topic you want to map.",
        )

        with st.expander("Settings"):
            n_pillars = st.slider("Pillars", 3, 8, 5)
            n_clusters = st.slider("Clusters per pillar", 2, 6, 4)

        generate = st.button(
            "Generate map",
            type="primary",
            use_container_width=True,
        )

        st.markdown("---")
        st.markdown(
            '<div class="section-label">Connections</div>',
            unsafe_allow_html=True,
        )
        if GEMINI_API_KEY:
            st.markdown(
                '<span><span class="status-dot dot-green"></span>Gemini API</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span><span class="status-dot dot-red"></span>Gemini API</span>',
                unsafe_allow_html=True,
            )
        if SERP_API_KEY:
            st.markdown(
                '<span><span class="status-dot dot-green"></span>SERP API</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span><span class="status-dot dot-amber"></span>SERP API (optional)</span>',
                unsafe_allow_html=True,
            )

    # Generate
    if generate and seed:
        with st.status("Generating topical map...", expanded=True) as status:
            st.write("Analysing seed topic...")
            map_data = generate_topical_map(seed, n_pillars, n_clusters)
            if map_data:
                n_p = len(map_data.get("pillars", []))
                n_c = sum(len(p.get("clusters", []))
                          for p in map_data.get("pillars", []))
                n_x = len(map_data.get("cross_links", []))
                st.write(f"Generated {n_p} pillars, {n_c} clusters, {n_x} cross-links.")
                st.session_state["map_data"] = map_data
                status.update(label="Map generated", state="complete", expanded=False)
            else:
                status.update(label="Generation failed", state="error")

    # Render
    data = st.session_state.get("map_data")
    if data:
        results(data)
    else:
        landing()


if __name__ == "__main__":
    main()

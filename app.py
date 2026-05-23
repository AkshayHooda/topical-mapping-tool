"""
🌴  Tropical Authority Map — Topical Mapping Engine
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Production-grade Streamlit application for automated SEO
topical authority mapping, cluster analysis, and content
strategy generation.

Powered by Google Gemini AI · Plotly · NetworkX
"""

import streamlit as st
import google.generativeai as genai
import plotly.graph_objects as go
import networkx as nx
import requests
import json
import os
from typing import Optional
from dotenv import load_dotenv

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_AI_STUDIO_API_KEY", ""))
SERP_API_KEY = os.getenv("SERP_API_KEY", os.getenv("SEO_DATA_API_KEY", ""))
MODEL_NAME = "gemini-2.0-flash"

PALETTE = [
    "#00d4aa", "#7c3aed", "#f59e0b", "#3b82f6",
    "#ef4444", "#ec4899", "#14b8a6", "#f97316",
]

# ═══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Tropical Authority Map | Topical Mapping Engine",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════
# CUSTOM CSS — Premium Dark Theme
# ═══════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Globals ─────────────────────────────────────────────── */
:root {
    --bg:      #0a0f1e;
    --surface: #111827;
    --card:    #1a2332;
    --border:  #2a3a4e;
    --primary: #00d4aa;
    --second:  #7c3aed;
    --accent:  #f59e0b;
    --text:    #e2e8f0;
    --muted:   #64748b;
}

html, body, .stApp {
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background: linear-gradient(160deg, var(--bg) 0%, #0d1525 50%, #0f0a1e 100%) !important;
}

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1525 0%, #111827 100%) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Buttons ─────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, var(--primary), #00b894) !important;
    color: #0a0f1e !important;
    border: none !important;
    border-radius: 12px !important;
    padding: .65rem 1.5rem !important;
    font-weight: 700 !important;
    font-family: 'Inter', sans-serif !important;
    letter-spacing: .5px !important;
    text-transform: uppercase !important;
    transition: all .3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(0,212,170,.35) !important;
}

/* ── Metric cards ────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg, var(--card), rgba(26,35,50,.8));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.4rem 1rem;
    text-align: center;
    backdrop-filter: blur(12px);
    transition: transform .3s, box-shadow .3s;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 40px rgba(0,0,0,.35);
}
.metric-value {
    font-size: 2.4rem;
    font-weight: 800;
    line-height: 1.2;
}
.metric-label {
    font-size: .8rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-top: .4rem;
}

/* ── Hero ─────────────────────────────────────────────────── */
.hero-title {
    font-size: 3.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00d4aa 0%, #7c3aed 50%, #f59e0b 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    line-height: 1.15;
    margin-bottom: .3rem;
}
.hero-sub {
    text-align: center;
    color: var(--muted);
    font-size: 1.15rem;
    font-weight: 300;
    margin-bottom: 2.5rem;
}

/* ── Feature cards ───────────────────────────────────────── */
.feat-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2rem 1.6rem;
    transition: transform .3s, border-color .3s;
}
.feat-card:hover {
    transform: translateY(-4px);
    border-color: var(--primary);
}

/* ── Tabs ─────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: var(--card) !important;
    border-radius: 10px !important;
    color: var(--muted) !important;
    border: 1px solid var(--border) !important;
    padding: .5rem 1.2rem !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg,
        rgba(0,212,170,.15), rgba(124,58,237,.15)) !important;
    color: var(--primary) !important;
    border-color: var(--primary) !important;
}

/* ── Expanders ───────────────────────────────────────────── */
.stExpander {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* ── Keyword chips ───────────────────────────────────────── */
.kw-chip {
    display: inline-block;
    background: rgba(0,212,170,.08);
    border: 1px solid rgba(0,212,170,.22);
    border-radius: 8px;
    padding: .25rem .7rem;
    margin: .15rem .2rem;
    font-size: .78rem;
    color: var(--primary);
}

/* ── Status badges ───────────────────────────────────────── */
.badge { display:inline-flex; align-items:center; gap:6px;
         padding:4px 12px; border-radius:20px; font-size:.8rem; font-weight:500; }
.badge-ok   { background:rgba(0,212,170,.1);  color:#00d4aa;
              border:1px solid rgba(0,212,170,.3); }
.badge-warn { background:rgba(245,158,11,.1); color:#f59e0b;
              border:1px solid rgba(245,158,11,.3); }
.badge-err  { background:rgba(239,68,68,.1);  color:#ef4444;
              border:1px solid rgba(239,68,68,.3); }

/* ── Headings ────────────────────────────────────────────── */
h1,h2,h3,h4 { color: var(--text) !important; font-family:'Inter',sans-serif !important; }

/* ── Metrics widget ──────────────────────────────────────── */
div[data-testid="stMetric"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: .8rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════
# AI ENGINE — GEMINI
# ═══════════════════════════════════════════════════════════════
def generate_topical_map(
    seed: str, n_pillars: int = 5, n_clusters: int = 4
) -> Optional[dict]:
    """Generate a structured topical authority map via Gemini."""
    if not GEMINI_API_KEY:
        st.error("🔑 **GEMINI_API_KEY** is missing. Add it to your `.env`.")
        return None

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(
        MODEL_NAME,
        generation_config={"response_mime_type": "application/json", "temperature": 0.7},
    )

    prompt = f"""You are an elite SEO strategist and topical-authority architect.

Given the seed topic **"{seed}"**, generate a comprehensive topical
authority map optimised for building complete topical coverage and
search dominance.

Generate exactly {n_pillars} pillar topics, each with exactly
{n_clusters} supporting cluster articles. Include cross-linking
opportunities between clusters of *different* pillars.

Return **valid JSON only** with this exact structure:

{{
  "seed_topic": "{seed}",
  "niche_summary": "2-3 sentence overview of the niche",
  "pillars": [
    {{
      "id": "p1",
      "title": "Pillar Page Title (5-8 words, keyword-optimised)",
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
          "title": "Cluster Article Title (6-10 words)",
          "slug": "url-friendly-slug",
          "description": "Brief description (1 sentence)",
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
      "anchor_suggestion": "suggested anchor text",
      "reason": "why these topics connect"
    }}
  ]
}}

Rules:
- All IDs unique: p1…pN for pillars, cX_Y for clusters (X=pillar#).
- Estimated volumes should be realistic for the niche.
- Difficulty 1-100.
- Cross-links MUST connect clusters from DIFFERENT pillars.
- Include at least {n_pillars * 2} cross-links.
- Keywords must be realistic long-tail variations."""

    try:
        resp = model.generate_content(prompt)
        text = resp.text.strip()

        # Unwrap optional markdown fences
        if "```json" in text:
            text = text.split("```json", 1)[1].rsplit("```", 1)[0]
        elif "```" in text:
            text = text.split("```", 1)[1].rsplit("```", 1)[0]

        return json.loads(text.strip())

    except json.JSONDecodeError as exc:
        st.error(f"⚠️ Failed to parse Gemini response as JSON: {exc}")
        return None
    except Exception as exc:
        st.error(f"⚠️ Gemini API error: {exc}")
        return None


# ═══════════════════════════════════════════════════════════════
# SERP INTELLIGENCE (optional enrichment)
# ═══════════════════════════════════════════════════════════════
def fetch_serp_data(keyword: str) -> dict:
    """Attempt to pull live SERP metrics for a keyword."""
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


# ═══════════════════════════════════════════════════════════════
# GRAPH ENGINE
# ═══════════════════════════════════════════════════════════════
def build_graph(data: dict) -> nx.Graph:
    """Construct a NetworkX graph from the topical-map payload."""
    G = nx.Graph()
    seed = data.get("seed_topic", "Seed Topic")

    G.add_node("seed", label=seed, node_type="seed", color="#ffffff", size=48)

    for idx, pillar in enumerate(data.get("pillars", [])):
        pid = pillar["id"]
        color = PALETTE[idx % len(PALETTE)]
        G.add_node(pid, label=pillar["title"], node_type="pillar",
                   color=color, size=30, meta=pillar)
        G.add_edge("seed", pid, etype="hub")

        for cl in pillar.get("clusters", []):
            cid = cl["id"]
            G.add_node(cid, label=cl["title"], node_type="cluster",
                       color=color, size=14, meta=cl)
            G.add_edge(pid, cid, etype="spoke")

    for lnk in data.get("cross_links", []):
        src, tgt = lnk.get("from_id", ""), lnk.get("to_id", "")
        if G.has_node(src) and G.has_node(tgt):
            G.add_edge(src, tgt, etype="cross")

    return G


# ═══════════════════════════════════════════════════════════════
# PLOTLY VISUALISATION
# ═══════════════════════════════════════════════════════════════
def plot_authority_map(G: nx.Graph) -> go.Figure:
    """Render an interactive Plotly network from a NetworkX graph."""
    pos = nx.spring_layout(G, k=2.8, iterations=80, seed=42)

    # ── Edges ───────────────────────────────────────────────
    struct_x, struct_y = [], []
    cross_x, cross_y = [], []
    for u, v, d in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        bucket_x = cross_x if d.get("etype") == "cross" else struct_x
        bucket_y = cross_y if d.get("etype") == "cross" else struct_y
        bucket_x.extend([x0, x1, None])
        bucket_y.extend([y0, y1, None])

    traces = []
    if struct_x:
        traces.append(go.Scatter(
            x=struct_x, y=struct_y, mode="lines",
            line=dict(width=1.3, color="rgba(42,58,78,.7)"),
            hoverinfo="none", showlegend=False,
        ))
    if cross_x:
        traces.append(go.Scatter(
            x=cross_x, y=cross_y, mode="lines",
            line=dict(width=0.8, color="rgba(245,158,11,.25)", dash="dot"),
            hoverinfo="none", showlegend=False,
        ))

    # ── Nodes (grouped) ────────────────────────────────────
    for ntype, legend, symbol in [
        ("seed", "Seed Topic", "diamond"),
        ("pillar", "Pillars", "circle"),
        ("cluster", "Clusters", "circle"),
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
                parts.append(m["description"][:130])
            if m.get("search_intent"):
                parts.append(f"Intent: {m['search_intent']}")
            if m.get("estimated_volume"):
                parts.append(f"Est. Volume: {m['estimated_volume']:,}/mo")
            if m.get("difficulty"):
                parts.append(f"Difficulty: {m['difficulty']}/100")
            hovers.append("<br>".join(parts))

        show_text = ntype in ("seed", "pillar")
        traces.append(go.Scatter(
            x=xs, y=ys,
            mode="markers+text" if show_text else "markers",
            marker=dict(
                size=sizes, color=colors, symbol=symbol,
                line=dict(width=2, color="#0a0f1e"), opacity=0.95,
            ),
            text=labels if show_text else None,
            textposition="top center",
            textfont=dict(size=9, color="#e2e8f0", family="Inter"),
            hovertext=hovers,
            hoverinfo="text",
            name=legend,
            showlegend=True,
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0a0f1e",
        plot_bgcolor="#0a0f1e",
        font=dict(family="Inter", color="#e2e8f0"),
        legend=dict(
            x=0.01, y=0.99,
            bgcolor="rgba(17,24,39,.88)",
            bordercolor="#2a3a4e", borderwidth=1, font_size=11,
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        height=640,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        hoverlabel=dict(
            bgcolor="#1a2332", bordercolor="#2a3a4e",
            font_size=12, font_family="Inter",
        ),
        dragmode="pan",
    )
    return fig


# ═══════════════════════════════════════════════════════════════
# UI — COMPONENTS
# ═══════════════════════════════════════════════════════════════
def _metric(label: str, value, color: str = "#00d4aa"):
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-value" style="
                background:linear-gradient(135deg,{color},{color}cc);
                -webkit-background-clip:text;
                -webkit-text-fill-color:transparent;">{value}</div>
            <div class="metric-label">{label}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def _landing():
    """Hero splash when no map has been generated yet."""
    st.markdown("", unsafe_allow_html=True)
    st.markdown("", unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">🌴 Tropical Authority Map</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-sub">AI-Powered Topical Authority Mapping Engine<br>'
        "Generate comprehensive content strategies in seconds.</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    cards = [
        ("🧠", "AI Cluster Engine",
         "Gemini-powered semantic topic clustering with intent classification and keyword mapping."),
        ("📊", "Visual Authority Map",
         "Interactive network graphs revealing topic hierarchy, relationships, and cross-link opportunities."),
        ("🚀", "Content Strategy",
         "Prioritised publishing roadmap with opportunity scores, content types, and keyword targets."),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3], cards):
        with col:
            st.markdown(
                f"""<div class="feat-card">
                    <div style="font-size:2.6rem;margin-bottom:.6rem">{icon}</div>
                    <div style="font-size:1.05rem;font-weight:700;color:#e2e8f0;
                         margin-bottom:.4rem">{title}</div>
                    <div style="font-size:.88rem;color:#64748b">{desc}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def _results(data: dict):
    """Full results dashboard."""
    G = build_graph(data)
    pillars = data.get("pillars", [])
    total_clusters = sum(len(p.get("clusters", [])) for p in pillars)
    cross_links = len(data.get("cross_links", []))
    total_vol = sum(p.get("estimated_volume", 0) for p in pillars) + sum(
        c.get("estimated_volume", 0) for p in pillars for c in p.get("clusters", [])
    )

    # ── Metrics row ────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _metric("Pillar Topics", len(pillars), "#00d4aa")
    with m2:
        _metric("Cluster Articles", total_clusters, "#7c3aed")
    with m3:
        _metric("Cross-Links", cross_links, "#f59e0b")
    with m4:
        _metric("Est. Total Volume", f"{total_vol:,}", "#3b82f6")

    st.markdown("")

    # ── Tabs ───────────────────────────────────────────────
    tab_map, tab_cl, tab_str, tab_exp = st.tabs(
        ["🗺️  Authority Map", "📂  Cluster Breakdown",
         "📋  Content Strategy", "📥  Export"]
    )

    # — MAP —
    with tab_map:
        st.markdown(f"### Topical Authority Map — *{data.get('seed_topic', '')}*")
        if data.get("niche_summary"):
            st.caption(data["niche_summary"])
        fig = plot_authority_map(G)
        st.plotly_chart(fig, use_container_width=True,
                        config={"scrollZoom": True, "displayModeBar": True})

    # — CLUSTERS —
    with tab_cl:
        st.markdown("### Pillar & Cluster Breakdown")
        for idx, pillar in enumerate(pillars):
            color = PALETTE[idx % len(PALETTE)]
            n_cl = len(pillar.get("clusters", []))
            with st.expander(
                f"🏛️ {pillar['title']}  —  {n_cl} clusters",
                expanded=(idx == 0),
            ):
                pc1, pc2 = st.columns([2.5, 1])
                with pc1:
                    st.markdown(f"**{pillar.get('description', '')}**")
                    st.caption(
                        f"Intent: `{pillar.get('search_intent','N/A')}` · "
                        f"Type: `{pillar.get('content_type','N/A')}` · "
                        f"Priority: `{pillar.get('priority','N/A')}`"
                    )
                with pc2:
                    vol = pillar.get("estimated_volume", 0)
                    diff = pillar.get("difficulty", 0)
                    st.metric("Est. Volume", f"{vol:,}/mo")
                    st.progress(min(diff, 100), text=f"Difficulty: {diff}/100")

                st.markdown("---")
                for cl in pillar.get("clusters", []):
                    cc1, cc2 = st.columns([3, 1])
                    with cc1:
                        st.markdown(f"**↳ {cl['title']}**")
                        st.caption(
                            f"{cl.get('description','')}  \n"
                            f"Intent: `{cl.get('search_intent','')}` · "
                            f"Type: `{cl.get('content_type','')}`"
                        )
                        kws = cl.get("target_keywords", [])
                        if kws:
                            chips = " ".join(
                                f'<span class="kw-chip">{k}</span>' for k in kws
                            )
                            st.markdown(chips, unsafe_allow_html=True)
                    with cc2:
                        cv = cl.get("estimated_volume", 0)
                        cd = cl.get("difficulty", 0)
                        st.caption(
                            f"📈 {cv:,}/mo · 💪 {cd}/100 · "
                            f"⭐ {cl.get('priority', '-')}"
                        )

    # — STRATEGY —
    with tab_str:
        st.markdown("### Content Publishing Strategy")
        st.markdown(
            "Prioritised roadmap ranked by **opportunity score** "
            "(volume ÷ difficulty)."
        )

        rows = []
        for pillar in pillars:
            vol = pillar.get("estimated_volume", 0)
            diff = max(pillar.get("difficulty", 1), 1)
            rows.append(dict(
                title=pillar["title"], kind="🏛️ Pillar",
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
                    title=cl["title"], kind="📄 Cluster",
                    intent=cl.get("search_intent", ""),
                    fmt=cl.get("content_type", ""),
                    vol=cv, diff=cd,
                    opp=round(cv / cd, 1),
                    pri=cl.get("priority", "medium"),
                ))

        rows.sort(key=lambda r: r["opp"], reverse=True)

        # Opportunity scatter
        fig_s = go.Figure()
        for r in rows:
            mc = "#00d4aa" if r["kind"].startswith("🏛") else "#7c3aed"
            ms = 20 if r["kind"].startswith("🏛") else 10
            fig_s.add_trace(go.Scatter(
                x=[r["diff"]], y=[r["vol"]],
                mode="markers+text",
                marker=dict(size=ms, color=mc, opacity=.85,
                            line=dict(width=1, color="#0a0f1e")),
                text=[r["title"][:28]],
                textposition="top center",
                textfont=dict(size=8, color="#94a3b8"),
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
        fig_s.add_annotation(x=20, y=max_vol * .92,
                             text="🎯 Quick Wins", showarrow=False,
                             font=dict(size=13, color="#00d4aa"))
        fig_s.add_annotation(x=80, y=max_vol * .92,
                             text="🏆 High Value", showarrow=False,
                             font=dict(size=13, color="#f59e0b"))
        fig_s.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0a0f1e", plot_bgcolor="#111827",
            xaxis=dict(title="Difficulty →", gridcolor="#1e293b"),
            yaxis=dict(title="Search Volume →", gridcolor="#1e293b"),
            height=420, margin=dict(l=60, r=20, t=30, b=50),
            font=dict(family="Inter", color="#e2e8f0"),
        )
        st.plotly_chart(fig_s, use_container_width=True)

        st.markdown("#### 📋 Ranked Content Queue")
        for rank, r in enumerate(rows[:25], 1):
            dot = {"high": "🟢", "medium": "🟡"}.get(r["pri"], "⚪")
            st.markdown(
                f"`{rank:02d}` {dot} **{r['title']}** — {r['kind']} · "
                f"`{r['intent']}` · Opp: **{r['opp']}** · "
                f"Vol: {r['vol']:,} · Diff: {r['diff']}"
            )

    # — EXPORT —
    with tab_exp:
        st.markdown("### Export Your Topical Map")
        fname = data.get("seed_topic", "export").replace(" ", "_").lower()
        st.download_button(
            "⬇️  Download Full Map (JSON)",
            data=json.dumps(data, indent=2, ensure_ascii=False),
            file_name=f"topical_map_{fname}.json",
            mime="application/json",
            use_container_width=True,
        )
        with st.expander("🔍 Raw JSON Preview"):
            st.json(data)


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    # ── Sidebar ────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🌴 Tropical Authority")
        st.caption("Topical Mapping Engine v1.0")
        st.markdown("---")

        seed = st.text_input(
            "🎯 Seed Topic",
            placeholder="e.g., Indoor Gardening",
            help="The core topic you want to build topical authority around.",
        )

        with st.expander("⚙️ Map Settings"):
            n_pillars = st.slider(
                "Number of Pillars", 3, 8, 5,
                help="Hub pages forming the topical backbone.",
            )
            n_clusters = st.slider(
                "Clusters per Pillar", 2, 6, 4,
                help="Supporting spoke articles under each pillar.",
            )

        generate = st.button(
            "🚀 Generate Authority Map",
            type="primary",
            use_container_width=True,
        )

        st.markdown("---")
        st.markdown("##### 🔌 API Status")
        if GEMINI_API_KEY:
            st.markdown(
                '<span class="badge badge-ok">✅ Gemini Connected</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="badge badge-err">❌ Gemini Missing</span>',
                unsafe_allow_html=True,
            )
        if SERP_API_KEY:
            st.markdown(
                '<span class="badge badge-ok">✅ SERP Connected</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="badge badge-warn">⚠️ SERP Optional</span>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.caption("Built with Streamlit · Gemini · Plotly · NetworkX")

    # ── Generate ───────────────────────────────────────────
    if generate and seed:
        with st.status("🧠 Building your topical authority map…", expanded=True) as status:
            st.write("🔍 Analysing seed topic…")
            map_data = generate_topical_map(seed, n_pillars, n_clusters)
            if map_data:
                n_p = len(map_data.get("pillars", []))
                n_c = sum(len(p.get("clusters", [])) for p in map_data.get("pillars", []))
                n_x = len(map_data.get("cross_links", []))
                st.write(f"✅ Generated {n_p} pillars with {n_c} clusters")
                st.write(f"🔗 Mapped {n_x} cross-link opportunities")
                st.session_state["map_data"] = map_data
                status.update(label="✅ Authority map complete!", state="complete", expanded=False)
            else:
                status.update(label="❌ Generation failed — check API key", state="error")

    # ── Render ─────────────────────────────────────────────
    data = st.session_state.get("map_data")
    if data:
        _results(data)
    else:
        _landing()


if __name__ == "__main__":
    main()

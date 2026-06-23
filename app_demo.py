"""
SentimentAPI – Streamlit Demo UI
A beautiful dark-mode interface for testing the sentiment classifier.

Run:
    streamlit run app_demo.py

Make sure the FastAPI server is running on http://localhost:8000
    uvicorn src.api.main:app --reload
"""
from __future__ import annotations

import time
from datetime import datetime

import plotly.graph_objects as go
import requests
import streamlit as st

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentAPI – BERT Classifier",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #0f0f1a 100%);
    min-height: 100vh;
}

/* ── Header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    margin-bottom: 1rem;
}
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    font-size: 1.1rem;
    color: #94a3b8;
    margin-top: 0.5rem;
    font-weight: 400;
}

/* ── Cards ── */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    backdrop-filter: blur(12px);
    margin-bottom: 1rem;
}

/* ── Sentiment Result Badge ── */
.sentiment-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0.5rem 1.2rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 1.1rem;
    letter-spacing: 0.5px;
    margin: 0.5rem 0;
}
.badge-positive {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #10b981;
}
.badge-negative {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.4);
    color: #ef4444;
}
.badge-neutral {
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(245, 158, 11, 0.4);
    color: #f59e0b;
}

/* ── Score Display ── */
.big-score {
    font-size: 3.5rem;
    font-weight: 800;
    line-height: 1;
}

/* ── History Items ── */
.history-item {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

/* ── Status Dot ── */
.status-dot-online {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
    animation: pulse 2s infinite;
    margin-right: 6px;
}
.status-dot-offline {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #ef4444;
    margin-right: 6px;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* ── Streamlit overrides ── */
.stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
}
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.3px !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4) !important;
}
.stTab [data-baseweb="tab"] {
    color: #94a3b8 !important;
    font-weight: 500 !important;
}
.stTab [aria-selected="true"] {
    color: #a78bfa !important;
}
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "api_status" not in st.session_state:
    st.session_state.api_status = None
if "model_info" not in st.session_state:
    st.session_state.model_info = {}


# ─── Helper Functions ─────────────────────────────────────────────────────────

def check_api_health() -> tuple[bool, dict]:
    """Ping the /health endpoint."""
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=3)
        if resp.status_code == 200:
            return True, resp.json()
        return False, {}
    except Exception:
        return False, {}


def call_predict(text: str) -> dict | None:
    """Call /predict endpoint."""
    try:
        resp = requests.post(
            f"{API_BASE}/predict",
            json={"text": text},
            timeout=30,
        )
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API error {resp.status_code}: {resp.text}")
        return None
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Make sure it's running on http://localhost:8000")
        return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def call_batch_predict(texts: list[str]) -> dict | None:
    """Call /predict/batch endpoint."""
    try:
        resp = requests.post(
            f"{API_BASE}/predict/batch",
            json={"texts": texts},
            timeout=60,
        )
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API error {resp.status_code}: {resp.text}")
        return None
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Make sure it's running on http://localhost:8000")
        return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def sentiment_config(label: str) -> tuple[str, str, str]:
    """Return (emoji, css_class, color) for a sentiment label."""
    configs = {
        "POSITIVE": ("😊", "badge-positive", "#10b981"),
        "NEGATIVE": ("😞", "badge-negative", "#ef4444"),
        "NEUTRAL":  ("😐", "badge-neutral",  "#f59e0b"),
    }
    return configs.get(label, ("❓", "badge-neutral", "#94a3b8"))


def render_gauge(score: float, color: str) -> go.Figure:
    """Render a Plotly gauge chart for the confidence score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        number={"suffix": "%", "font": {"size": 28, "color": "#e2e8f0", "family": "Inter"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(255,255,255,0.05)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40],  "color": "rgba(255,255,255,0.02)"},
                {"range": [40, 70], "color": "rgba(255,255,255,0.04)"},
                {"range": [70, 100],"color": "rgba(255,255,255,0.06)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.75,
                "value": score * 100,
            },
        },
        title={"text": "Confidence", "font": {"color": "#94a3b8", "size": 13}},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=220,
        margin=dict(t=40, b=0, l=20, r=20),
    )
    return fig


def render_score_bars(all_scores: dict) -> go.Figure:
    """Horizontal bar chart for all 3 class scores."""
    labels = list(all_scores.keys())
    values = [v * 100 for v in all_scores.values()]
    colors = {
        "POSITIVE": "#10b981",
        "NEUTRAL":  "#f59e0b",
        "NEGATIVE": "#ef4444",
    }
    bar_colors = [colors.get(l, "#6366f1") for l in labels]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(
            color=bar_colors,
            opacity=0.85,
            line=dict(width=0),
        ),
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
        textfont=dict(color="#e2e8f0", size=13),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=160,
        margin=dict(t=10, b=10, l=10, r=60),
        xaxis=dict(
            range=[0, 110],
            showgrid=False,
            showticklabels=False,
            zeroline=False,
        ),
        yaxis=dict(
            tickfont=dict(color="#e2e8f0", size=13, family="Inter"),
            showgrid=False,
        ),
        showlegend=False,
    )
    return fig


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ API Status")

    if st.button("🔄 Check Connection", key="health_btn"):
        alive, info = check_api_health()
        st.session_state.api_status = alive
        st.session_state.model_info = info

    status = st.session_state.api_status
    if status is True:
        st.markdown('<span class="status-dot-online"></span> **API Online**', unsafe_allow_html=True)
        info = st.session_state.model_info
        if info:
            st.markdown(f"""
            <div class="glass-card" style="margin-top:0.5rem;">
                <div style="color:#94a3b8;font-size:0.8rem;">Model</div>
                <div style="color:#e2e8f0;font-size:0.85rem;word-break:break-all;">{info.get('model_name','–')}</div>
                <div style="margin-top:0.5rem;color:#94a3b8;font-size:0.8rem;">Device</div>
                <div style="color:#e2e8f0;font-size:0.85rem;">{'🎮 ' if info.get('device')=='cuda' else '💻 '}{info.get('device','–').upper()}</div>
                <div style="margin-top:0.5rem;color:#94a3b8;font-size:0.8rem;">Mode</div>
                <div style="color:#e2e8f0;font-size:0.85rem;">{'🔬 Fine-tuned' if info.get('is_fine_tuned') else '🌐 Pre-trained'}</div>
            </div>
            """, unsafe_allow_html=True)
    elif status is False:
        st.markdown('<span class="status-dot-offline"></span> **API Offline**', unsafe_allow_html=True)
        st.caption("Start the API:\n```\nuvicorn src.api.main:app --reload\n```")
    else:
        st.caption("Click above to check API status.")

    st.divider()

    st.markdown("### 📜 History")
    if st.session_state.history:
        if st.button("🗑️ Clear History", key="clear_btn"):
            st.session_state.history = []
            st.rerun()
        for item in reversed(st.session_state.history[-10:]):
            emoji, _, color = sentiment_config(item["label"])
            st.markdown(
                f'<div class="history-item">'
                f'<span style="color:#94a3b8;font-size:0.8rem;max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{item["preview"]}</span>'
                f'<span style="color:{color};font-weight:600;font-size:0.8rem;">{emoji} {item["label"]}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No predictions yet.")

    st.divider()
    st.markdown("### 🚀 Quick Start")
    st.code("uvicorn src.api.main:app --reload", language="bash")
    st.code("streamlit run app_demo.py", language="bash")


# ─── Main Content ─────────────────────────────────────────────────────────────

# Hero Header
st.markdown("""
<div class="hero-header">
    <h1 class="hero-title">🎯 SentimentAPI</h1>
    <p class="hero-subtitle">Fine-tuned BERT Classifier · Positive · Neutral · Negative</p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_single, tab_batch, tab_about = st.tabs(["🔍 Single Analysis", "📦 Batch Analysis", "ℹ️ About"])


# ─── Tab 1: Single Analysis ───────────────────────────────────────────────────
with tab_single:
    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### ✍️ Enter Text")
        user_text = st.text_area(
            label="Text input",
            placeholder="Type or paste your text here…\n\nExample: I absolutely loved the new product update! The UI is stunning.",
            height=200,
            label_visibility="collapsed",
            key="single_input",
        )
        char_count = len(user_text)
        col_c1, col_c2 = st.columns([3, 1])
        with col_c1:
            color_c = "#ef4444" if char_count > 4500 else "#94a3b8"
            st.markdown(f'<span style="color:{color_c};font-size:0.8rem;">{char_count}/5000 characters</span>', unsafe_allow_html=True)
        with col_c2:
            analyze_btn = st.button("Analyze →", key="analyze_single")
        st.markdown('</div>', unsafe_allow_html=True)

        # Example prompts
        st.markdown("#### 💡 Try Examples")
        examples = [
            "I absolutely love this! Best purchase I've made all year.",
            "It's okay, nothing particularly good or bad about it.",
            "Terrible experience. Completely disappointed and frustrated.",
            "The movie was a masterpiece, truly breathtaking cinematography!",
            "The package arrived late and the product was broken.",
        ]
        for ex in examples:
            text = ex[:55] + "..." if len(ex) > 55 else ex

            if st.button(text, key=f"ex_{ex[:20]}"):
                st.session_state["single_input"] = ex
                st.rerun()

    with col_result:
        st.markdown("#### 📊 Result")
        if analyze_btn:
            if not user_text.strip():
                st.warning("Please enter some text to analyze.")
            else:
                with st.spinner("Analyzing sentiment..."):
                    start_time = time.time()
                    result = call_predict(user_text)
                    elapsed_ms = (time.time() - start_time) * 1000

                if result:
                    label = result["label"]
                    score = result["score"]
                    all_scores = result["all_scores"]
                    emoji, badge_cls, color = sentiment_config(label)

                    # Save to history
                    st.session_state.history.append({
                        "label": label,
                        "score": score,
                        "preview": result.get("text_preview", user_text[:50]),
                        "time": datetime.now().strftime("%H:%M:%S"),
                    })

                    # Result card
                    st.markdown(f"""
                    <div class="glass-card" style="border-color:{color}33;text-align:center;">
                        <div style="font-size:4rem;margin-bottom:0.5rem;">{emoji}</div>
                        <div class="sentiment-badge {badge_cls}" style="margin:auto;">
                            {label}
                        </div>
                        <div style="color:#94a3b8;font-size:0.85rem;margin-top:1rem;">
                            Analyzed in {elapsed_ms:.0f}ms
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Gauge chart
                    st.plotly_chart(
                        render_gauge(score, color),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )

                    # Score breakdown
                    st.markdown("**Score Breakdown**")
                    st.plotly_chart(
                        render_score_bars(all_scores),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center;padding:3rem 1rem;min-height:300px;
                 display:flex;flex-direction:column;align-items:center;justify-content:center;">
                <div style="font-size:3rem;margin-bottom:1rem;opacity:0.3;">🎯</div>
                <div style="color:#475569;font-size:1rem;">
                    Enter text and click <strong style="color:#6366f1;">Analyze →</strong><br>
                    to see sentiment results here
                </div>
            </div>
            """, unsafe_allow_html=True)


# ─── Tab 2: Batch Analysis ────────────────────────────────────────────────────
with tab_batch:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📝 Paste Multiple Texts")
    st.caption("Enter one sentence/review per line. Maximum 100 texts at a time.")
    batch_input = st.text_area(
        label="Batch input",
        placeholder=(
            "I love this product!\n"
            "The service was terrible and slow.\n"
            "It's okay, pretty average.\n"
            "Absolutely fantastic experience!\n"
            "Would not recommend to anyone."
        ),
        height=220,
        label_visibility="collapsed",
        key="batch_input",
    )

    lines = [l.strip() for l in batch_input.splitlines() if l.strip()]
    col_b1, col_b2 = st.columns([3, 1])
    with col_b1:
        color_b = "#ef4444" if len(lines) > 100 else "#94a3b8"
        st.markdown(f'<span style="color:{color_b};font-size:0.8rem;">{len(lines)}/100 texts</span>', unsafe_allow_html=True)
    with col_b2:
        batch_btn = st.button("Analyze All →", key="analyze_batch")
    st.markdown('</div>', unsafe_allow_html=True)

    if batch_btn:
        if not lines:
            st.warning("Please enter at least one text.")
        elif len(lines) > 100:
            st.error("Maximum 100 texts per batch request.")
        else:
            with st.spinner(f"Analyzing {len(lines)} texts..."):
                result = call_batch_predict(lines)

            if result and "results" in result:
                results = result["results"]

                # Summary metrics
                pos_count = sum(1 for r in results if r["label"] == "POSITIVE")
                neg_count = sum(1 for r in results if r["label"] == "NEGATIVE")
                neu_count = sum(1 for r in results if r["label"] == "NEUTRAL")
                avg_conf = sum(r["score"] for r in results) / len(results)

                st.markdown("#### 📈 Batch Summary")
                mc1, mc2, mc3, mc4 = st.columns(4)
                with mc1:
                    st.metric("😊 Positive", pos_count, f"{pos_count/len(results)*100:.0f}%")
                with mc2:
                    st.metric("😐 Neutral", neu_count, f"{neu_count/len(results)*100:.0f}%")
                with mc3:
                    st.metric("😞 Negative", neg_count, f"{neg_count/len(results)*100:.0f}%")
                with mc4:
                    st.metric("🎯 Avg Confidence", f"{avg_conf*100:.1f}%")

                # Pie chart
                pie_fig = go.Figure(go.Pie(
                    labels=["POSITIVE", "NEUTRAL", "NEGATIVE"],
                    values=[pos_count, neu_count, neg_count],
                    hole=0.6,
                    marker=dict(
                        colors=["#10b981", "#f59e0b", "#ef4444"],
                        line=dict(color="rgba(0,0,0,0)", width=0),
                    ),
                    textfont=dict(color="#e2e8f0", family="Inter"),
                ))
                pie_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=280,
                    showlegend=True,
                    legend=dict(font=dict(color="#e2e8f0")),
                    margin=dict(t=20, b=20, l=20, r=20),
                    annotations=[dict(
                        text=f"<b>{len(results)}</b><br>texts",
                        x=0.5, y=0.5,
                        font=dict(color="#e2e8f0", size=16, family="Inter"),
                        showarrow=False,
                    )],
                )
                st.plotly_chart(pie_fig, use_container_width=True, config={"displayModeBar": False})

                # Detailed results table
                st.markdown("#### 📋 Detailed Results")
                for i, (text, res) in enumerate(zip(lines, results)):
                    emoji, badge_cls, color = sentiment_config(res["label"])
                    preview = text[:80] + "..." if len(text) > 80 else text
                    st.markdown(f"""
                    <div class="history-item" style="padding:0.9rem 1.2rem;">
                        <div>
                            <span style="color:#475569;font-size:0.75rem;">#{i+1}</span>
                            <span style="color:#cbd5e1;font-size:0.9rem;margin-left:0.5rem;">{preview}</span>
                        </div>
                        <div style="text-align:right;min-width:140px;">
                            <span style="color:{color};font-weight:700;font-size:0.9rem;">{emoji} {res['label']}</span>
                            <span style="color:#475569;font-size:0.8rem;display:block;">{res['score']*100:.1f}%</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)


# ─── Tab 3: About ─────────────────────────────────────────────────────────────
with tab_about:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="glass-card">
            <h4 style="color:#a78bfa;margin:0 0 1rem;">🧠 Model Architecture</h4>
            <table style="width:100%;color:#cbd5e1;font-size:0.9rem;">
                <tr><td style="color:#94a3b8;padding:0.3rem 0;">Base</td><td>bert-base-uncased</td></tr>
                <tr><td style="color:#94a3b8;padding:0.3rem 0;">Shortcut</td><td>nlptown/bert-base-multilingual-uncased-sentiment</td></tr>
                <tr><td style="color:#94a3b8;padding:0.3rem 0;">Classes</td><td>3 (POSITIVE · NEUTRAL · NEGATIVE)</td></tr>
                <tr><td style="color:#94a3b8;padding:0.3rem 0;">Dataset</td><td>tweet_eval / sentiment</td></tr>
                <tr><td style="color:#94a3b8;padding:0.3rem 0;">Training</td><td>45,615 tweets</td></tr>
                <tr><td style="color:#94a3b8;padding:0.3rem 0;">Epochs</td><td>5 (GPU, fp16)</td></tr>
                <tr><td style="color:#94a3b8;padding:0.3rem 0;">Optimizer</td><td>AdamW, lr=2e-5</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="glass-card">
            <h4 style="color:#a78bfa;margin:0 0 1rem;">🔗 API Endpoints</h4>
            <table style="width:100%;color:#cbd5e1;font-size:0.9rem;">
                <tr>
                    <td style="padding:0.3rem 0;"><span style="background:#1e3a5f;color:#60a5fa;padding:2px 6px;border-radius:4px;font-size:0.75rem;font-weight:600;">GET</span></td>
                    <td style="color:#94a3b8;">/health</td>
                    <td>Liveness check</td>
                </tr>
                <tr>
                    <td style="padding:0.3rem 0;"><span style="background:#1a3a2a;color:#34d399;padding:2px 6px;border-radius:4px;font-size:0.75rem;font-weight:600;">POST</span></td>
                    <td style="color:#94a3b8;">/predict</td>
                    <td>Single text</td>
                </tr>
                <tr>
                    <td style="padding:0.3rem 0;"><span style="background:#1a3a2a;color:#34d399;padding:2px 6px;border-radius:4px;font-size:0.75rem;font-weight:600;">POST</span></td>
                    <td style="color:#94a3b8;">/predict/batch</td>
                    <td>Up to 100 texts</td>
                </tr>
                <tr>
                    <td style="padding:0.3rem 0;"><span style="background:#1a3a2a;color:#34d399;padding:2px 6px;border-radius:4px;font-size:0.75rem;font-weight:600;">POST</span></td>
                    <td style="color:#94a3b8;">/model/reload</td>
                    <td>Hot-swap model</td>
                </tr>
                <tr>
                    <td style="padding:0.3rem 0;"><span style="background:#1e3a5f;color:#60a5fa;padding:2px 6px;border-radius:4px;font-size:0.75rem;font-weight:600;">GET</span></td>
                    <td style="color:#94a3b8;">/docs</td>
                    <td>Swagger UI</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card">
        <h4 style="color:#a78bfa;margin:0 0 1rem;">🚀 Workflow</h4>
        <div style="display:flex;gap:1.5rem;flex-wrap:wrap;color:#cbd5e1;font-size:0.9rem;">
            <div style="flex:1;min-width:200px;">
                <div style="color:#6366f1;font-weight:700;margin-bottom:0.5rem;">Step 1 — Quick Start</div>
                <code style="color:#a78bfa;background:rgba(99,102,241,0.1);padding:4px 8px;border-radius:6px;display:block;">
                uvicorn src.api.main:app --reload</code>
                <div style="margin-top:0.5rem;color:#94a3b8;font-size:0.8rem;">
                Uses nlptown pre-trained model immediately — no training needed.
                </div>
            </div>
            <div style="flex:1;min-width:200px;">
                <div style="color:#6366f1;font-weight:700;margin-bottom:0.5rem;">Step 2 — Fine-tune (GPU)</div>
                <code style="color:#a78bfa;background:rgba(99,102,241,0.1);padding:4px 8px;border-radius:6px;display:block;">
                python -m src.train.train</code>
                <div style="margin-top:0.5rem;color:#94a3b8;font-size:0.8rem;">
                ~20 min on modern GPU. Saves to saved_model/.
                </div>
            </div>
            <div style="flex:1;min-width:200px;">
                <div style="color:#6366f1;font-weight:700;margin-bottom:0.5rem;">Step 3 — Hot Reload</div>
                <code style="color:#a78bfa;background:rgba(99,102,241,0.1);padding:4px 8px;border-radius:6px;display:block;">
                POST /model/reload</code>
                <div style="margin-top:0.5rem;color:#94a3b8;font-size:0.8rem;">
                Switch to fine-tuned model without restarting.
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

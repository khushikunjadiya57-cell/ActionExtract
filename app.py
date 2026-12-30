

from __future__ import annotations

from datetime import datetime

import streamlit as st

from ai_engine import AIEngineError, analyze_meeting
from dashboard import render_dashboard


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ActionExtract",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. INITIALIZE SESSION STATE
# ============================================================

def _init_state() -> None:
    """Initialize application session variables."""

    defaults = {
        "page": "Dashboard",
        "current_analysis": None,
        "history": [],
        "notes": "",
        "edit_version": 0
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ============================================================
# 3. CUSTOM APPLICATION STYLING
# ============================================================

def _styles() -> None:
    """Apply custom CSS to the Streamlit application."""

    st.markdown(
        """
        <style>

        @import url(
            'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap'
        );

        :root {
            --navy: #172033;
            --muted: #59667b;
            --border: #e4e8ef;
            --accent: #4f66d0;
        }

        /* Main application */

        .stApp {
            background: #fbfcfe;
            color: var(--navy);
        }

        .block-container {
            max-width: 1240px;
            padding: 2.5rem 3rem 4rem;
        }

        html, body, [class*="css"] {
            font-family: Inter, -apple-system,
            BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        /* Headings */

        h1, h2, h3 {
            color: var(--navy);
            letter-spacing: -0.025em;
        }

        h1 {
            font-size: 2rem !important;
            margin-bottom: 0.35rem !important;
        }

        h2 {
            font-size: 1.35rem !important;
        }

        h3 {
            font-size: 1.1rem !important;
        }

        /* Dashboard subtitle */

        .subtitle {
            color: var(--muted);
            font-size: 1rem;
            margin-bottom: 1rem;
            line-height: 1.7;
        }

        /* Section headings */

        .section-kicker {
            color: var(--muted);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin: 1.2rem 0 0.5rem;
        }

        /* Metric cards */

        .metric-card {
            border: 1px solid var(--border);
            border-radius: 6px;
            background: #ffffff;
            padding: 1rem 1.1rem;
            min-height: 100px;
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 600;
        }

        .metric-value {
            color: var(--navy);
            font-size: 1.65rem;
            font-weight: 700;
            margin-top: 0.25rem;
        }

        .metric-note {
            color: #637087;
            font-size: 0.7rem;
            margin-top: 0.15rem;
        }

        /* Meeting summary */

        .summary-box {
            background: #ffffff;
            border: 1px solid var(--border);
            border-left: 3px solid var(--accent);
            border-radius: 5px;
            padding: 1rem 1.1rem;
            line-height: 1.6;
            color: #3c4658;
            margin-bottom: 0.75rem;
            overflow-wrap: anywhere;
        }

        /* Meeting insights */

        .insight-row {
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 0.75rem 0;
            color: var(--muted);
            font-size: 0.9rem;
        }

        .insight-row strong {
            color: var(--navy);
            font-weight: 600;
            text-align: right;
            overflow-wrap: anywhere;
        }

        /* Sidebar */

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] .block-container {
            padding: 2rem 1.25rem;
        }

        /* Application logo */

        .wordmark {
            color: var(--navy);
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 2rem;
        }

        .wordmark span {
            color: var(--accent);
        }

        /* Buttons */

        .stButton > button,
        .stDownloadButton > button {
            border-radius: 5px;
            border: 1px solid var(--border);
            font-weight: 500;
        }

        .stButton > button[kind="primary"] {
            background: var(--accent);
            border-color: var(--accent);
            color: white;
        }

        .stButton > button[kind="primary"]:hover {
            background: #4058be;
            border-color: #4058be;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: var(--accent);
        }

        /* Input fields */

        textarea {
            border-radius: 6px !important;
        }

        /* Responsive layout */

        @media (max-width: 768px) {

            .block-container {
                padding: 2rem 1rem;
            }

            h1 {
                font-size: 1.6rem !important;
            }

            .metric-card {
                min-height: 85px;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

def _sidebar() -> None:
    """Display the application sidebar."""

    with st.sidebar:

        # Application logo
        st.markdown(
            '<div class="wordmark">'
            'Action<span>Extract</span>'
            '</div>',
            unsafe_allow_html=True
        )

        # About section removed
        pages = [
            "Dashboard",
            "New Analysis",
            "Meeting History"
        ]

        # Create navigation buttons
        for label in pages:

            button_type = (
                "primary"
                if st.session_state.page == label
                else "secondary"
            )

            if st.button(
                label,
                key=f"nav_{label}",
                width="stretch",
                type=button_type
            ):
                st.session_state.page = label
                st.rerun()

        # Sidebar footer
        st.markdown(
            """
            <br>
            <div style="
                color:#637087;
                font-size:0.75rem;
                line-height:1.6;
            ">
                Meeting intelligence for clear
                ownership and follow-through.
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 5. APPLICATION HEADER
# ============================================================

def _header() -> None:
    """Display the main application header."""

    st.markdown("# ActionExtract")

    st.markdown(
        """
        <div class="subtitle">
            Meeting Intelligence Dashboard
            <br>
            Turn conversations into clear actions.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 6. NEW MEETING ANALYSIS
# ============================================================

def _new_analysis() -> None:
    """Collect meeting notes and send them to Gemini."""

    st.markdown("## New Meeting Analysis")

    st.write(
        "Paste notes from a meeting and ActionExtract "
        "will identify tasks, owners, deadlines, "
        "decisions, and open questions."
    )

    placeholder = (
        "We discussed the upcoming college technology event. "
        "Riya will design the posters by January 5. "
        "Rahul will contact sponsors, but no deadline "
        "has been decided..."
    )

    # Meeting notes input
    notes = st.text_area(
        "Meeting notes",
        value=st.session_state.notes,
        placeholder=placeholder,
        height=250,
        label_visibility="collapsed",
        key="meeting_notes"
    )

    # Save notes in session state
    st.session_state.notes = notes

    # Analyze button
    if st.button(
        "Analyze Meeting",
        type="primary",
        width="content"
    ):

        # Validate empty input
        if not notes.strip():
            st.error(
                "Please enter meeting notes before analyzing."
            )
            return

        # Display loading indicator
        with st.spinner("Analyzing meeting notes..."):

            try:
                # Call Gemini through ai_engine.py
                analysis = analyze_meeting(notes)

            except AIEngineError as exc:
                st.error(str(exc))
                return

            except Exception:
                st.error(
                    "An unexpected error occurred while "
                    "analyzing the meeting. Please try again."
                )
                return

        # Save current analysis
        st.session_state.current_analysis = analysis

        # Save analysis in meeting history
        now = datetime.now()

        st.session_state.history.insert(
            0,
            {
                "id": now.isoformat(),
                "created": now.strftime("%d %b %Y, %H:%M"),
                "notes": notes,
                "analysis": analysis
            }
        )

        # Reset editor state for the new meeting
        st.session_state.edit_version += 1

        st.session_state.pop("status_filter", None)
        st.session_state.pop("task_search", None)

        # Navigate to dashboard
        st.session_state.page = "Dashboard"

        st.rerun()


# ============================================================
# 7. MEETING HISTORY
# ============================================================

def _history() -> None:
    """Display previous meeting analyses."""

    st.markdown("## Meeting History")

    st.write(
        "Analyses are stored in this browser session only."
    )

    # Check whether any meetings exist
    if not st.session_state.history:

        st.info(
            "Your analyzed meetings will appear here."
        )

        return

    # Display each stored meeting
    for index, item in enumerate(st.session_state.history):

        analysis = item["analysis"]

        with st.container(border=True):

            col1, col2 = st.columns([4, 1])

            with col1:

                summary = analysis.get(
                    "summary",
                    "Meeting analysis"
                )

                # Create a short preview
                preview = summary[:120]

                if len(summary) > 120:
                    preview += "..."

                st.text(preview)

                task_count = len(
                    analysis.get("tasks", [])
                )

                decision_count = len(
                    analysis.get("decisions", [])
                )

                st.caption(
                    f"{item['created']} · "
                    f"{task_count} tasks · "
                    f"{decision_count} decisions"
                )

            with col2:

                # Reopen previous meeting
                if st.button(
                    "Open",
                    key=f"open_history_{index}",
                    width="stretch"
                ):

                    st.session_state.current_analysis = analysis

                    st.session_state.edit_version += 1

                    st.session_state.pop(
                        "status_filter",
                        None
                    )

                    st.session_state.pop(
                        "task_search",
                        None
                    )

                    st.session_state.page = "Dashboard"

                    st.rerun()


# ============================================================
# 8. DASHBOARD PAGE
# ============================================================

def _dashboard() -> None:
    """Display the current meeting dashboard."""

    if st.session_state.current_analysis:

        st.session_state.current_analysis = render_dashboard(
            st.session_state.current_analysis
        )

    else:

        st.markdown("## Start with your next meeting")

        st.write(
            "Paste meeting notes to extract responsibilities, "
            "deadlines, decisions, and follow-up questions "
            "in one view."
        )

        if st.button(
            "Create new analysis",
            type="primary"
        ):

            st.session_state.page = "New Analysis"

            st.rerun()


# ============================================================
# 9. MAIN APPLICATION FUNCTION
# ============================================================

def main() -> None:
    """Main entry point of ActionExtract."""

    # Initialize session variables
    _init_state()

    # Apply application styling
    _styles()

    # Display sidebar
    _sidebar()

    # Display header
    _header()

    # Get currently selected page
    page = st.session_state.page

    # Handle page navigation
    if page == "New Analysis":

        _new_analysis()

    elif page == "Meeting History":

        _history()

    else:

        _dashboard()


# ============================================================
# 10. START APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
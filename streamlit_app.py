import uuid
import streamlit as st

import ai
import database
import rag


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ParcelPilot Support Agent",
    page_icon="📦",
    layout="centered"
)


# =========================================================
# INITIALIZE DATABASE AND VECTOR STORE
# =========================================================

@st.cache_resource
def initialize_project():
    """
    Initialize SQLite database and Chroma vector store.

    @st.cache_resource prevents Streamlit from rebuilding
    these resources every time the page reruns.
    """

    database.init_db()
    rag.build_vector_store()

    return True


initialize_project()


# =========================================================
# STREAMLIT SESSION STATE
# =========================================================

# Unique conversation/session ID
if "session_id" not in st.session_state:
    st.session_state.session_id = (
        f"streamlit-{uuid.uuid4().hex}"
    )


# Current incident ID
if "incident_id" not in st.session_state:
    st.session_state.incident_id = None


# Messages displayed in the Streamlit UI
if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("📦 ParcelPilot")

    st.write(
        "AI Support & Troubleshooting Agent"
    )

    st.divider()

    # -----------------------------------------
    # Session information
    # -----------------------------------------

    st.subheader("Session")

    st.caption("Session ID")

    st.code(
        st.session_state.session_id,
        language=None
    )


    # -----------------------------------------
    # Incident information
    # -----------------------------------------

    if st.session_state.incident_id:

        st.caption("Active Incident")

        st.code(
            st.session_state.incident_id,
            language=None
        )

    else:

        st.caption("Active Incident")

        st.write("No active incident")


    st.divider()


    # -----------------------------------------
    # New conversation button
    # -----------------------------------------

    if st.button(
        "🗑️ New Conversation",
        use_container_width=True
    ):

        # Generate new session
        st.session_state.session_id = (
            f"streamlit-{uuid.uuid4().hex}"
        )

        # Remove active incident
        st.session_state.incident_id = None

        # Clear UI messages
        st.session_state.messages = []

        st.rerun()


# =========================================================
# MAIN PAGE
# =========================================================

st.title("📦 ParcelPilot Support")

st.caption(
    "Ask questions about ParcelPilot documentation "
    "or report a technical issue for investigation."
)


# =========================================================
# WELCOME MESSAGE
# =========================================================

if len(st.session_state.messages) == 0:

    with st.chat_message("assistant"):

        st.markdown(
            """
Hello! I'm the **ParcelPilot Support Agent**.

You can ask me things like:

- What does `ORD-500` mean?
- How does the orders service work?
- My orders page is failing.
- Login is very slow.
- The authentication service is returning errors.

For active problems, I can investigate using service status,
logs, support documentation, and previous incident reports.
"""
        )


# =========================================================
# DISPLAY EXISTING MESSAGES
# =========================================================

for message in st.session_state.messages:

    role = message.get("role", "assistant")
    content = message.get("content", "")

    with st.chat_message(role):

        st.markdown(content)


        # -----------------------------------------
        # Show diagnostic information
        # -----------------------------------------

        if role == "assistant":

            metadata = message.get("metadata")

            if metadata:

                actions = metadata.get(
                    "actions_taken",
                    []
                )

                evidence = metadata.get(
                    "evidence",
                    []
                )

                incident_status = metadata.get(
                    "incident_status"
                )

                incident_id = metadata.get(
                    "incident_id"
                )

                notes = metadata.get(
                    "notes"
                )


                if (
                    actions
                    or evidence
                    or incident_status
                    or incident_id
                    or notes
                ):

                    with st.expander(
                        "🔍 Investigation Details"
                    ):

                        # Incident ID
                        if incident_id:

                            st.markdown(
                                f"**Incident ID:** "
                                f"`{incident_id}`"
                            )


                        # Incident Status
                        if incident_status:

                            st.markdown(
                                f"**Incident Status:** "
                                f"`{incident_status}`"
                            )


                        # Actions
                        if actions:

                            st.markdown(
                                "**Actions Taken:**"
                            )

                            for action in actions:

                                st.markdown(
                                    f"- `{action}`"
                                )


                        # Evidence
                        if evidence:

                            st.markdown(
                                "**Evidence:**"
                            )

                            for index, item in enumerate(
                                evidence,
                                start=1
                            ):

                                st.markdown(
                                    f"**Evidence {index}**"
                                )

                                st.code(
                                    str(item),
                                    language="text"
                                )


                        # Notes
                        if notes:

                            st.markdown(
                                "**Internal Notes:**"
                            )

                            st.write(notes)


# =========================================================
# CHAT INPUT
# =========================================================

user_message = st.chat_input(
    "Ask ParcelPilot support..."
)


# =========================================================
# PROCESS USER MESSAGE
# =========================================================

if user_message:

    # -----------------------------------------
    # Save user message to Streamlit state
    # -----------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )


    # -----------------------------------------
    # Display user message
    # -----------------------------------------

    with st.chat_message("user"):

        st.markdown(user_message)


    # -----------------------------------------
    # Generate assistant response
    # -----------------------------------------

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "ParcelPilot is processing your request..."
            ):

                response = ai.process_chat(
                    session_id=st.session_state.session_id,
                    message=user_message,
                    incident_id=st.session_state.incident_id
                )


            # -----------------------------------------
            # Extract response fields
            # -----------------------------------------

            answer = response.get(
                "answer",
                "No response was generated."
            )

            actions = response.get(
                "actions_taken",
                []
            )

            evidence = response.get(
                "evidence",
                []
            )

            incident_status = response.get(
                "incident_status"
            )

            notes = response.get(
                "notes"
            )

            incident_id = response.get(
                "incident_id"
            )


            # -----------------------------------------
            # Display AI answer
            # -----------------------------------------

            st.markdown(answer)


            # -----------------------------------------
            # Save active incident ID
            # -----------------------------------------

            if incident_id:

                st.session_state.incident_id = (
                    incident_id
                )


            # -----------------------------------------
            # Display diagnostics
            # -----------------------------------------

            if (
                actions
                or evidence
                or incident_status
                or incident_id
                or notes
            ):

                with st.expander(
                    "🔍 Investigation Details"
                ):

                    # Incident ID
                    if incident_id:

                        st.markdown(
                            f"**Incident ID:** "
                            f"`{incident_id}`"
                        )


                    # Incident Status
                    if incident_status:

                        st.markdown(
                            f"**Incident Status:** "
                            f"`{incident_status}`"
                        )


                    # Actions Taken
                    if actions:

                        st.markdown(
                            "**Actions Taken:**"
                        )

                        for action in actions:

                            st.markdown(
                                f"- `{action}`"
                            )


                    # Evidence
                    if evidence:

                        st.markdown(
                            "**Evidence:**"
                        )

                        for index, item in enumerate(
                            evidence,
                            start=1
                        ):

                            st.markdown(
                                f"**Evidence {index}**"
                            )

                            st.code(
                                str(item),
                                language="text"
                            )


                    # Internal Notes
                    if notes:

                        st.markdown(
                            "**Internal Notes:**"
                        )

                        st.write(notes)


            # -----------------------------------------
            # Save assistant response to UI history
            # -----------------------------------------

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "metadata": response
                }
            )


        except Exception as error:

            error_message = (
                f"An error occurred while processing "
                f"your request:\n\n`{error}`"
            )

            st.error(error_message)


            # Save error message
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message
                }
            )
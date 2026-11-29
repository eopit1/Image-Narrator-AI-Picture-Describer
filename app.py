import io
import streamlit as st
from gtts import gTTS
from PIL import Image, UnidentifiedImageError

from ai_engine import describe_image, build_prompt


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Image Narrator",
    page_icon="🖼️",
    layout="wide"
)


# ==================================================
# 2. SESSION STATE
# ==================================================

if "description" not in st.session_state:
    st.session_state.description = None

if "comparison" not in st.session_state:
    st.session_state.comparison = None

if "last_image" not in st.session_state:
    st.session_state.last_image = None
if "history" not in st.session_state:
    st.session_state.history = []

if "audio_data" not in st.session_state:
    st.session_state.audio_data = None

if "followup_answer" not in st.session_state:
    st.session_state.followup_answer = None

# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: 750;
        margin-bottom: 0;
    }

    .subtitle {
        color: #888888;
        font-size: 16px;
        margin-top: 5px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 650;
    }

    div.stButton > button {
        border-radius: 9px;
        min-height: 45px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 4. HEADER
# ==================================================

st.markdown(
    '<p class="main-title">🖼️ Image Narrator</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-powered image understanding, '
    'description and visual analysis.</p>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 5. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("⚙️ Configuration")

    st.subheader("Analysis Settings")

    task = st.selectbox(
        "Analysis Type",
        [
            "Image Description",
            "Object Identification",
            "Scene Analysis",
            "Ask a Question"
        ]
    )

    description_style = st.selectbox(
        "Description Style",
        [
            "General",
            "Accessibility",
            "Educational"
        ]
    )

    description_length = st.selectbox(
        "Response Length",
        [
            "Short",
            "Medium",
            "Detailed"
        ],
        index=1
    )

    st.divider()

    st.subheader("Prompt Engineering")

    technique = st.selectbox(
        "Prompting Technique",
        [
            "Zero-shot",
            "Few-shot",
            "Persona-based",
            "Structured"
        ]
    )

    st.caption(
        "Choose how the AI receives instructions "
        "to complete the image analysis."
    )

    st.divider()

    st.subheader("AI Parameters")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.1
    )

    top_p = st.slider(
        "Top-p",
        min_value=0.1,
        max_value=1.0,
        value=0.9,
        step=0.05
    )

    max_tokens = st.slider(
        "Maximum Output Tokens",
        min_value=100,
        max_value=2000,
        value=800,
        step=100
    )

    st.caption(
        "Temperature controls response variability. "
        "Top-p controls token sampling diversity. "
        "Maximum tokens limits response length."
    )

    st.divider()

    st.caption(
        "Powered by Groq vision AI."
    )


# ==================================================
# 6. QUESTION INPUT
# ==================================================

question = ""

if task == "Ask a Question":

    question = st.text_input(
        "What would you like to know about the image?",
        placeholder="Example: What objects are visible?"
    )


# ==================================================
# 7. IMAGE UPLOAD
# ==================================================

st.markdown(
    '<p class="section-title">Upload an Image</p>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an image from your device",
    type=["jpg", "jpeg", "png", "webp"],
    help="Maximum image size: 10 MB."
)


# ==================================================
# 8. IMAGE PROCESSING
# ==================================================

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    # Clear previous results when a different image is uploaded
    image_identifier = (
        uploaded_file.name,
        len(image_bytes),
        hash(image_bytes)
    )

    if image_identifier != st.session_state.last_image:

        st.session_state.description = None
        st.session_state.comparison = None
        st.session_state.audio_data = None
        st.session_state.followup_answer = None

        st.session_state.last_image = image_identifier

    # Check file size
    if uploaded_file.size > 10 * 1024 * 1024:

        st.error(
            "Image is too large. Maximum allowed size is 10 MB."
        )

    else:

        try:

            # Open and load image
            image = Image.open(
                io.BytesIO(image_bytes)
            )

            image.load()

            if image.format not in [
                "JPEG",
                "PNG",
                "WEBP"
            ]:

                raise ValueError(
                    "Unsupported image format."
                )

            if image.width < 1 or image.height < 1:

                raise ValueError(
                    "Invalid image dimensions."
                )

            # Image preview and information
            st.divider()

            left, right = st.columns([1.5, 1])

            with left:

                st.subheader("Image Preview")

                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

            with right:

                st.subheader("Image Information")

                st.metric(
                    "Image Width",
                    f"{image.width} px"
                )

                st.metric(
                    "Image Height",
                    f"{image.height} px"
                )

                st.metric(
                    "File Size",
                    f"{uploaded_file.size / 1024:.2f} KB"
                )

                st.write(
                    "**Format:**",
                    image.format
                )

                st.write(
                    "**Filename:**",
                    uploaded_file.name
                )


            # ==================================================
            # 9. ANALYSIS BUTTONS
            # ==================================================

            st.divider()

            st.subheader("AI Image Analysis")

            col1, col2 = st.columns(2)

            with col1:

                analyse_button = st.button(
                    "✨ Analyse Image",
                    use_container_width=True,
                    type="primary"
                )

            with col2:

                compare_button = st.button(
                    "🧪 Compare AI Responses",
                    use_container_width=True
                )


            # ==================================================
            # 10. GENERATE DESCRIPTION
            # ==================================================

            if analyse_button:

                if task == "Ask a Question" and not question.strip():

                    st.warning(
                        "Please enter a question first."
                    )

                else:

                    prompt = build_prompt(
                        task=task,
                        technique=technique,
                        description_style=description_style,
                        description_length=description_length,
                        question=question
                    )

                    try:

                        with st.spinner(
                            "AI is analysing your image..."
                        ):

                            result = describe_image(
                                image_bytes=image_bytes,
                                mime_type=uploaded_file.type,
                                prompt=prompt,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                top_p=top_p
                            )

                        st.session_state.description = result
                        st.session_state.comparison = None
                        st.session_state.audio_data = None
                        st.session_state.followup_answer = None

                        # Save the analysis in history
                        st.session_state.history.append({
                            "filename": uploaded_file.name,
                            "task": task,
                            "technique": technique,
                            "description": result
                        })

                        st.success(
                            "Image analysis completed!"
                        )

                    except Exception as e:

                        st.error(
                            "Unable to generate the description."
                        )

                        st.caption(
                            f"Technical details: {e}"
                        )


            # ==================================================
            # 11. COMPARE AI RESPONSES
            # ==================================================

            if compare_button:

                if task == "Ask a Question" and not question.strip():

                    st.warning(
                        "Please enter a question first."
                    )

                else:

                    prompt = build_prompt(
                        task=task,
                        technique=technique,
                        description_style=description_style,
                        description_length=description_length,
                        question=question
                    )

                    try:

                        with st.spinner(
                            "Generating two AI responses..."
                        ):

                            # First response: lower temperature
                            response_low = describe_image(
                                image_bytes=image_bytes,
                                mime_type=uploaded_file.type,
                                prompt=prompt,
                                temperature=0.2,
                                max_tokens=max_tokens,
                                top_p=top_p
                            )

                            # Second response: higher temperature
                            response_high = describe_image(
                                image_bytes=image_bytes,
                                mime_type=uploaded_file.type,
                                prompt=prompt,
                                temperature=0.8,
                                max_tokens=max_tokens,
                                top_p=top_p
                            )

                        st.session_state.comparison = {
                            "low": response_low,
                            "high": response_high
                        }

                        st.session_state.description = None

                        st.success(
                            "Comparison completed!"
                        )

                    except Exception as e:

                        st.error(
                            "Unable to complete the comparison."
                        )

                        st.caption(
                            f"Technical details: {e}"
                        )


        except (UnidentifiedImageError, OSError, ValueError) as e:

            st.error(
                "The uploaded file could not be processed."
            )

            st.caption(
                str(e)
            )


else:

    st.info(
        "Upload an image to begin analysing it."
    )

    st.markdown(
        """
        ### What Image Narrator can do

- Generate image descriptions.
- Identify visible objects.
- Analyse scenes and environments.
- Answer questions about uploaded images.
- Demonstrate different prompt engineering methods.
- Compare AI responses using different parameters.
        """
    )


# ==================================================
# 12. DISPLAY NORMAL RESULT
# ==================================================

if st.session_state.description:

    st.divider()

    st.subheader("📝 Generated Description")

    st.markdown(
        st.session_state.description
    )

    # Download description
    st.download_button(
        label="⬇️ Download Description",
        data=st.session_state.description,
        file_name="image_description.txt",
        mime="text/plain"
    )

    st.divider()

    # Text-to-speech
    st.subheader("🔊 Audio Narration")

    if st.button("Generate Audio Narration"):

        try:

            with st.spinner("Generating audio..."):

                audio_file = io.BytesIO()

                speech = gTTS(
                    text=st.session_state.description,
                    lang="en"
                )

                speech.write_to_fp(audio_file)

                st.session_state.audio_data = (
                    audio_file.getvalue()
                )

            st.success("Audio generated successfully!")

        except Exception as e:

            st.error("Unable to generate audio.")

            st.caption(str(e))

    if st.session_state.audio_data:

        st.audio(
            st.session_state.audio_data,
            format="audio/mp3"
        )

        st.download_button(
            "⬇️ Download Audio",
            data=st.session_state.audio_data,
            file_name="image_narration.mp3",
            mime="audio/mpeg"
        )

    st.divider()

    # Follow-up questions
    st.subheader("💬 Ask a Follow-up Question")

    followup_question = st.text_input(
        "Ask something about the uploaded image",
        key="followup_input",
        placeholder="Example: What is happening in the background?"
    )

    if st.button("Ask Follow-up Question"):

        if not followup_question.strip():

            st.warning("Please enter a question.")

        else:

            followup_prompt = build_prompt(
                task="Ask a Question",
                technique=technique,
                description_style=description_style,
                description_length=description_length,
                question=followup_question,
                previous_description=st.session_state.description
            )

            try:

                with st.spinner("Answering your question..."):

                    answer = describe_image(
                        image_bytes=image_bytes,
                        mime_type=uploaded_file.type,
                        prompt=followup_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        top_p=top_p
                    )

                st.session_state.followup_answer = answer

                st.session_state.history.append({
                    "filename": uploaded_file.name,
                    "task": "Follow-up: " + followup_question,
                    "technique": technique,
                    "description": answer
                })

            except Exception as e:

                st.error("Unable to answer the question.")

                st.caption(str(e))

    if st.session_state.followup_answer:

        st.markdown("**Answer:**")

        st.write(st.session_state.followup_answer)


# ==================================================
# 13. DISPLAY COMPARISON
# ==================================================

if st.session_state.comparison:

    st.divider()

    st.subheader(
        "🧪 Temperature Experiment"
    )

    st.write(
        "The following results use the same image "
        "and prompt but different temperature values."
    )

    low_col, high_col = st.columns(2)

    with low_col:

        st.markdown(
            "### Temperature: 0.2"
        )

        st.write(
            st.session_state.comparison["low"]
        )

    with high_col:

        st.markdown(
            "### Temperature: 0.8"
        )

        st.write(
            st.session_state.comparison["high"]
        )

    comparison_text = (
        "TEMPERATURE 0.2\n\n"
        + st.session_state.comparison["low"]
        + "\n\n"
        + "=" * 40
        + "\n\nTEMPERATURE 0.8\n\n"
        + st.session_state.comparison["high"]
    )

    st.download_button(
        label="⬇️ Download Comparison",
        data=comparison_text,
        file_name="temperature_comparison.txt",
        mime="text/plain"
    )


# ==================================================
# 14. CLEAR RESULTS
# ==================================================

if st.session_state.description or st.session_state.comparison:

    if st.button(
        "🗑️ Clear Analysis Results"
    ):

        st.session_state.description = None
        st.session_state.comparison = None

        st.rerun()


# ==================================================
# ANALYSIS HISTORY
# ==================================================

st.divider()

st.subheader("📚 Analysis History")

if st.session_state.history:

    for index, item in enumerate(
        reversed(st.session_state.history)
    ):

        with st.expander(
            f"{item['filename']} — {item['task']}"
        ):

            st.write(
                "**Prompt technique:**",
                item["technique"]
            )

            st.write(
                item["description"]
            )

    # Download entire history
    history_text = ""

    for item in st.session_state.history:

        history_text += (
            f"IMAGE: {item['filename']}\n"
            f"TASK: {item['task']}\n"
            f"PROMPT TECHNIQUE: {item['technique']}\n"
            f"RESULT:\n{item['description']}\n"
            + "=" * 50 + "\n\n"
        )

    st.download_button(
        "⬇️ Download Analysis History",
        data=history_text,
        file_name="image_narrator_history.txt",
        mime="text/plain"
    )

else:

    st.info("Your analysis history will appear here.")


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.caption(
    "Image Narrator | AI-powered image understanding "
    "and visual analysis"
)
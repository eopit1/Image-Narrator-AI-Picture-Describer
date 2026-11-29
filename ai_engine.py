
import os
import base64

from dotenv import load_dotenv
from groq import Groq


# Load API key from the .env file
load_dotenv()

# Keep the model that you have already tested successfully.
MODEL_NAME = "qwen/qwen3.8-27b"


def build_prompt(
    task,
    technique,
    description_style,
    description_length,
    question="",
    previous_description=""
):
    """
    Build the instruction sent to the AI.

    Supports four prompt engineering techniques:
    zero-shot, few-shot, persona and structured prompting.
    """

    # Select the main task
    if task == "Image Description":

        task_instruction = """
        Describe the uploaded image.

        Identify the main subjects, objects, activities,
        colours, surroundings and important visual details.
        Explain the relationships between visible elements.
        """

    elif task == "Object Identification":

        task_instruction = """
        Identify the important visible objects in the image.

        Organise the objects into a clear list.
        Include their approximate positions and visible
        characteristics where possible.

        Do not claim to identify objects that cannot
        reasonably be distinguished.
        """

    elif task == "Scene Analysis":

        task_instruction = """
        Analyse the overall scene in the image.

        Discuss:
        - The environment and setting.
        - The main subjects and activities.
        - The arrangement of objects.
        - The background and foreground.
        - Important visual relationships.

        Separate visible observations from uncertain
        interpretations.
        """

    elif task == "Ask a Question":

        task_instruction = f"""
        Answer the user's question using the uploaded image.

        Previous image analysis:
        {previous_description}

        User's question:
        {question}

        Give a direct, clear answer.

        Use the image as your primary source of information.
        You may use the previous analysis as additional context.

        Only provide information supported by the image.
        If the answer cannot be determined, say so.
        """
    else:

        task_instruction = "Describe the uploaded image."


    # Description style
    style_instructions = {

        "General":
            "Use clear, natural and informative language.",

        "Accessibility":
            """
            You are assisting someone who cannot see the image.
            Prioritise the position, appearance and actions
            of subjects, along with their surroundings.
            """,

        "Educational":
            """
            Explain the visible content in a way that
            a student can understand. Explain relevant
            visual relationships and concepts.
            """
    }

    style_instruction = style_instructions[description_style]


    # Description length
    length_instructions = {

        "Short":
            "Keep the answer concise, approximately 1-3 sentences.",

        "Medium":
            "Write approximately one or two informative paragraphs.",

        "Detailed":
            """
            Provide a thorough analysis with relevant details.
            Explain the main subjects, environment, activities
            and relationships between visible elements.
            """
    }

    length_instruction = length_instructions[description_length]


    # Prompt engineering techniques

    if technique == "Zero-shot":

        technique_instruction = """
        Complete the task using the instructions provided.
        No examples are supplied. Apply your visual
        understanding directly to the image.
        """

    elif technique == "Few-shot":

        technique_instruction = """
        Follow the style and structure demonstrated
        in these examples.

        Example 1:
        Observation: A red car is parked beside a building.
        Description: A red car is stationary near a building.
        The vehicle is positioned in the foreground.

        Example 2:
        Observation: A person is holding an umbrella.
        Description: A person is standing while holding
        an umbrella above their head.

        Apply the same approach to the uploaded image.
        These examples demonstrate writing style only;
        do not assume the uploaded image contains these objects.
        """

    elif technique == "Persona-based":

        technique_instruction = """
        Act as a professional computer vision analyst
        and accessibility specialist.

        Carefully examine the visible content and provide
        an accurate, understandable explanation.
        Distinguish direct observations from assumptions.
        """

    elif technique == "Structured":

        technique_instruction = """
        Organise your response using these sections:

        1. Main Subject
        2. Objects and Their Positions
        3. Activities and Actions
        4. Environment and Background
        5. Important Visual Details

        Use headings and clear explanations.
        If a section cannot be determined, say so.
        """

    else:

        technique_instruction = ""


    # Combine the instructions
    final_prompt = f"""
    You are an AI image analysis assistant.

    TASK:
    {task_instruction}

    DESCRIPTION STYLE:
    {style_instruction}

    RESPONSE LENGTH:
    {length_instruction}

    PROMPTING METHOD:
    {technique_instruction}

    GENERAL RULES:
    - Only describe information supported by the image.
    - Do not invent names, locations or events.
    - Clearly communicate uncertainty.
    - Use readable and natural language.
    """

    return final_prompt


def describe_image(
    image_bytes,
    mime_type,
    prompt,
    temperature=0.4,
    max_tokens=800,
    top_p=0.9
):
    """
    Send an image and prompt to Groq.
    Return the generated text description.
    """

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:

        raise ValueError(
            "Groq API key is missing. Check your .env file."
        )

    if mime_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:

        raise ValueError(
            "Unsupported image format."
        )

    # Create Groq client
    client = Groq(api_key=api_key)

    # Convert image to Base64
    encoded_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    # Prepare image data URL
    image_url = (
        f"data:{mime_type};base64,{encoded_image}"
    )

    # Send image and prompt to Groq
    response = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    }
                ]
            }
        ],

        temperature=temperature,

        max_completion_tokens=max_tokens,

        top_p=top_p
    )

    # Extract the generated response
    description = response.choices[0].message.content

    if not description:

        raise ValueError(
            "The AI returned an empty response."
        )

    return description

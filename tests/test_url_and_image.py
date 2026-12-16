"""Unit tests for URL reading, URL memory, image generation, and image history."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from image_generator import (
    build_styled_image_prompt,
    detect_image_request,
    generate_ai_image,
)
from image_history import ConversationImageHistory
from url_memory import ConversationUrlMemory, is_url_followup_query
from url_reader import (
    UrlReadResponse,
    contains_url,
    extract_urls_from_text,
    read_url_content,
)


def test_url_detection_and_extraction() -> None:
    text = "Can you summarize https://example.com/blog/ai-2026? Thanks!"
    assert contains_url(text) is True
    assert extract_urls_from_text(text) == ["https://example.com/blog/ai-2026"]
    assert contains_url("Explain neural networks") is False


def test_html_url_reading_strips_noise() -> None:
    sample_html = """
    <html>
      <head><title>Sample AI Article</title></head>
      <body>
        <nav>Home | About | Login</nav>
        <main>
          <h1>Understanding Context Windows</h1>
          <p>Context windows define how many tokens an LLM can process at once.</p>
        </main>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    mock_resp.content = sample_html.encode("utf-8")
    mock_resp.text = sample_html
    mock_resp.raise_for_status = MagicMock()

    with patch("url_reader.requests.get", return_value=mock_resp):
        result = read_url_content("https://example.com/context", tavily_api_key="")

    assert result.success is True
    assert result.title == "Sample AI Article"
    assert "Understanding Context Windows" in result.content
    assert "Home | About | Login" not in result.content
    assert "Copyright 2026" not in result.content


def test_url_memory_per_conversation_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "test_chat.db"
    mem = ConversationUrlMemory(db_path=db_file)

    url_res = UrlReadResponse(
        url="https://docs.python.org/3/",
        normalized_url="https://docs.python.org/3/",
        title="Python 3 Documentation",
        headings=["Tutorial", "Library Reference"],
        content="Official Python 3 language and standard library documentation.",
        content_type="webpage",
        extraction_method="html_bs4",
        fetched_at="2026-12-15 12:00:00 UTC",
        success=True,
    )
    mem.save_url_content("conv_1", url_res)

    conv1_urls = mem.list_conversation_urls("conv_1")
    conv2_urls = mem.list_conversation_urls("conv_2")
    assert len(conv1_urls) == 1
    assert len(conv2_urls) == 0
    assert is_url_followup_query("Summarize this link in bullet points", conv1_urls) is True
    assert is_url_followup_query("Summarize this link in bullet points", conv2_urls) is False


def test_image_intent_detection_and_styles() -> None:
    pos = detect_image_request("Generate an anime-style character with a glowing sword")
    assert pos.is_image_request is True
    assert pos.detected_style == "anime"
    assert "character with a glowing sword" in pos.cleaned_prompt

    neg_info = detect_image_request("Explain how AI image generation works")
    assert neg_info.is_image_request is False

    neg_url = detect_image_request("Create a summary of https://example.com/image")
    assert neg_url.is_image_request is False

    styled = build_styled_image_prompt("futuristic city", "cinematic")
    assert "cinematic film still" in styled


def test_generate_ai_image_and_conversation_history(tmp_path: Path) -> None:
    fake_client = MagicMock()
    fake_client.text_to_image.return_value = Image.new("RGB", (64, 64), color="green")

    gen_res = generate_ai_image(
        prompt="futuristic city at sunset",
        hf_token="hf_test_valid_token",
        model="black-forest-labs/FLUX.1-schnell",
        style="cinematic",
        client=fake_client,
    )
    assert gen_res.success is True
    assert gen_res.image_bytes is not None

    history = ConversationImageHistory(
        db_path=tmp_path / "test_chat.db",
        images_dir=tmp_path / "gen_imgs",
    )
    saved_rec = history.save_generated_image("conv_alpha", gen_res)

    alpha_imgs = history.list_conversation_images("conv_alpha")
    beta_imgs = history.list_conversation_images("conv_beta")
    assert len(alpha_imgs) == 1
    assert len(beta_imgs) == 0
    assert history.load_image_bytes(saved_rec.file_path) == gen_res.image_bytes


def test_generate_ai_image_missing_token_fails_gracefully() -> None:
    res = generate_ai_image(
        prompt="a mountain lake",
        hf_token="",
    )
    assert res.success is False
    assert res.image_bytes is None
    assert "HF_TOKEN" in (res.error or "")
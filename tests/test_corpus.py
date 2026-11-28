from app.corpus import Topic, chunk_topic, html_to_text


def test_html_to_text_keeps_paragraphs_and_lists():
    text = html_to_text(
        '<p>A1C is a <a href="x">blood test</a>.</p><ul><li>One</li><li>Two &amp; three</li></ul>'
    )

    assert text == "A1C is a blood test.\n\n- One\n- Two & three"


def _topic(paragraphs: list[str]) -> Topic:
    return Topic(
        "1",
        "Gout",
        "https://medlineplus.gov/gout.html",
        ["Gouty arthritis"],
        [],
        "\n\n".join(paragraphs),
    )


def test_chunks_start_with_the_title_and_aliases():
    chunks = chunk_topic(_topic(["Gout is a kind of arthritis."]), size=500)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("Gout (also called Gouty arthritis)\n\nGout is a kind")


def test_chunks_pack_paragraphs_up_to_size_with_one_paragraph_overlap():
    paragraphs = [f"Paragraph {i} " + "x" * 80 for i in range(6)]

    chunks = chunk_topic(_topic(paragraphs), size=250)

    assert len(chunks) > 1
    bodies = [c.text.split("\n\n", 1)[1] for c in chunks]
    for previous, current in zip(bodies, bodies[1:], strict=False):
        assert current.split("\n\n")[0] == previous.split("\n\n")[-1]  # overlap
    assert all(p in "\n\n".join(bodies) for p in paragraphs)
    assert [c.id for c in chunks] == [f"1-{i}" for i in range(len(chunks))]

import gradio as gr, pandas as pd
from engine import analyze, analyze_batch

def single(text):
    try:
        r = analyze(text)
    except ValueError as e:
        raise gr.Error(str(e))
    head = f"## {r['priority']} priority ({r['score']}/100)\nSend to: **{r['category']}** | Human review: **{r['human_review']}**"
    table = pd.DataFrame([(k, str(r[k])) for k in
        ["sentiment", "confidence", "urgent_words", "entities", "masked_text"]],
        columns=["Feature", "Result"])
    return head, r["summary"], table, r["reply"]

def batch(path):
    if not path:
        raise gr.Error("Upload a CSV file with a 'text' column.")
    df = pd.read_csv(path)
    if "text" not in df.columns:
        raise gr.Error("The CSV needs a column named 'text'.")
    out = analyze_batch(df["text"].dropna().head(50))
    out.to_csv("triage_results.csv", index=False)
    return out, "triage_results.csv"

with gr.Blocks(title="ComplaintIQ") as demo:
    gr.Markdown("# ComplaintIQ\nTurns complaints into a prioritized action queue.")
    with gr.Tab("Single complaint"):
        box = gr.Textbox(label="Complaint (English)", lines=5)
        btn = gr.Button("Analyze complaint", variant="primary")
        head = gr.Markdown()
        summ = gr.Textbox(label="Summary")
        table = gr.Dataframe(label="NLP analysis", wrap=True)
        reply = gr.Textbox(label="Draft reply")
        btn.click(single, box, [head, summ, table, reply])
        gr.Examples([["The WiFi in the lab is down and our project deadline is today."],
                     ["A senior student keeps threatening me and I feel unsafe."]], box)
    with gr.Tab("Bulk CSV"):
        f = gr.File(label="CSV with a text column", file_types=[".csv"], type="filepath")
        go = gr.Button("Build priority queue")
        out = gr.Dataframe(wrap=True)
        dl = gr.File(label="Download results")
        go.click(batch, f, [out, dl])

if __name__ == "__main__":
    demo.launch()

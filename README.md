An NLP application that turns free-form complaints into a prioritized action queue.

Features
Sentiment analysis (RoBERTa)

Zero-shot department classification (DeBERTa v3)

Named entity recognition (BERT)

Summarization of long complaints (DistilBART)

Masking of phone numbers, CNIC numbers and email addresses

Explainable priority score with a human review flag

Gradio interface for single complaints and CSV files


How to run

Open ComplaintIQ_NLP_Lab.ipynb in Google Colab.

Select Runtime > Change runtime type > T4 GPU (optional).

Run the cells in order. Cell 7 prints a public link to the app.


Priority rule

score = 45 x negative probability + urgent keywords (15 each, max 30) + department weight, capped at 100. High: 60 or more, or a confident safety case. Medium: 35 to 59. Low: below 35.


Limitations

English only. The built-in test set has 18 sentences, so it is a functional check, not proof of real-world accuracy. Priority scores support staff decisions and do not replace them.


Author

Ramzan Naveed

"""Builds the PDF report of the 6 Dec 2026 MEGA-PNA run on the Pakistan synthetic mule network.
usage: build_pakistan_training_run_report_pdf.py <out.pdf>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether

OUT = Path(sys.argv[1])
HERE = Path(__file__).parent
FONTS = Path("/System/Library/Fonts/Supplemental")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "Arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONTS / "Arial Bold.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(FONTS / "Arial Italic.ttf")))
pdfmetrics.registerFont(TTFont("Head", str(FONTS / "Georgia Bold.ttf")))
registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-Bold")

INK = colors.HexColor("#0F1B2D")
MUTED = colors.HexColor("#46505F")
ACCENT = colors.HexColor("#0B6E5F")
RULE = colors.HexColor("#DAD6CB")
GOOD_BG = colors.HexColor("#E6F3EE")
WARN_BG = colors.HexColor("#FBF1E2")
HEAD_BG = colors.HexColor("#EFEDE6")

S = {
    "title": ParagraphStyle("title", fontName="Head", fontSize=20, leading=25, textColor=INK, spaceAfter=4),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=10.5, leading=14.5, textColor=MUTED, spaceAfter=12),
    "h1": ParagraphStyle("h1", fontName="Head", fontSize=14.5, leading=18.5, textColor=ACCENT, spaceBefore=12, spaceAfter=5, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=11, leading=14.5, textColor=INK, spaceBefore=7, spaceAfter=3, keepWithNext=1),
    "body": ParagraphStyle("body", fontName="Body", fontSize=10, leading=14.2, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10, leading=14, textColor=INK, leftIndent=14, bulletIndent=3, spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.6, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Body-Bold", fontSize=8.6, leading=11, textColor=INK),
    "small": ParagraphStyle("small", fontName="Body", fontSize=8.5, leading=11.5, textColor=MUTED, spaceAfter=4),
    "mono": ParagraphStyle("mono", fontName="Courier", fontSize=7.8, leading=10, textColor=INK),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def table(rows, widths, bold_rows=()):
    data = [[Paragraph(str(c), S["cellb" if i == 0 or i in bold_rows else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("LINEBELOW", (0, 0), (-1, 0), 0.8, MUTED)]))
    return t


def box(flowables, bg):
    t = Table([[flowables]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


# ---------------- charts ----------------
plt.rcParams.update({"font.family": "Arial", "font.size": 9})
TEAL, GREY, NAVY, AMBER = "#0B6E5F", "#B6B5B1", "#0F1B2D", "#B5651D"

# 1. training curve (evaluations every 4 epochs)
ep = [0, 3, 7, 11, 15, 19, 23]
val = [0.0, 0.4934, 0.5579, 0.5810, 0.5820, 0.5896, 0.5931]
test = [0.0, 0.3846, 0.4444, 0.4771, 0.4887, 0.4577, 0.4857]
fig, ax = plt.subplots(figsize=(6.4, 2.7), dpi=220)
ax.plot(ep, val, "-o", color=TEAL, lw=2, ms=4.5, label="Validation F1 (used to pick the checkpoint)")
ax.plot(ep, test, "-o", color=NAVY, lw=2, ms=4.5, label="Test F1 (reported only, never used to decide)")
ax.axhline(0.369, color=GREY, lw=1.4, ls="--")
ax.text(4.2, 0.325, "XGBoost baseline, test F1 0.37", fontsize=7.5, color="#6E6D69")
ax.annotate("kept: epoch 23\nval 0.593, test 0.486", (23, 0.5931), (16.2, 0.25), fontsize=7.5, color=TEAL,
            arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7))
ax.set_xticks(ep); ax.set_xlabel("Epoch (one epoch = 512 training steps)"); ax.set_ylabel("F1")
ax.set_ylim(0, 0.7); ax.grid(axis="y", color="#E3E6EB", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", fontsize=7.5, frameon=False)
fig.tight_layout(); curve_png = HERE / "report_training_curve.png"; fig.savefig(curve_png); plt.close(fig)

# 2. caught vs false alarms
names = ["CNIC\nmatching", "Device\nmatching", "XGBoost\n(transfer features)", "MEGA-PNA\n(ours)", "MEGA-PNA\n+ CNIC"]
caught = [0, 5, 44.3, 50, 50]
fa = [5, 3520, 82, 40, 45]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), dpi=220)
cols = [GREY, GREY, GREY, TEAL, TEAL]
axs[0].barh(names, caught, color=cols, height=0.6)
for i, v in enumerate(caught):
    axs[0].text(v + 1.5, i, f"{v:g}", va="center", fontsize=8)
axs[0].set_xlim(0, 70); axs[0].invert_yaxis(); axs[0].set_title("Fraud transfers caught (of 114)", fontsize=9)
axs[1].barh(names, fa, color=cols, height=0.6)
axs[1].set_xscale("log"); axs[1].set_xlim(1, 30000); axs[1].invert_yaxis(); axs[1].set_yticklabels([])
for i, v in enumerate(fa):
    axs[1].text(v * 1.25, i, f"{v:,}", va="center", fontsize=8)
axs[1].set_title("False alarms (of 199,108 normal; log scale)", fontsize=9)
for a in axs:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(axis="y", labelsize=7.5); a.tick_params(axis="x", labelsize=7.5)
fig.tight_layout(); bars_png = HERE / "report_caught_vs_false_alarms.png"; fig.savefig(bars_png); plt.close(fig)

# ---------------- document ----------------
st = []
st += [
    P("MEGA-PNA on Pakistani transfer data: training run report", "title"),
    P("TR@CE · 6 December 2026 · one run of our main model (MEGA-PNA) on a public synthetic Pakistani mule-network "
      "dataset, trained on Google Colab, with the comparison against identifier matching and a non-graph baseline. "
      "Written in plain language; numbers are exactly as logged.", "subtitle"),
    box([P("<b>In one paragraph.</b> At the proposal defence we were asked to test the model on Pakistani data. "
           "We took a public synthetic Pakistani dataset (1,000,000 transfers over 90 days across 6 banks and 2 wallets, "
           "with Raast and 1LINK IBFT channels), converted it into the format the official MEGA code reads, and trained "
           "MEGA-PNA on the first 66 days. The model sees only transfers (who paid whom, amount, time, channel), never "
           "CNIC or device. On the last 11 days, which it never saw, it caught <b>50 of 114</b> fraud transfers with "
           "<b>40 false alarms</b> among 199,108 normal transfers (test F1 <b>0.49</b>). A strong non-graph baseline "
           "(XGBoost) caught about 44 with 82 false alarms (F1 0.37). CNIC matching caught 0; device matching caught 5 "
           "with 3,520 false alarms. Limits: the data is synthetic, it is one run, and the model missed all 8 smurfing "
           "transfers.", "body")], GOOD_BG),
]

st += [P("1. Why we did this", "h1"),
       P("The supervisor's feedback at the proposal defence was that the model must be tested on Pakistani data. "
         "Real Pakistani bank data is not available to us, so we used the closest public option: a synthetic "
         "dataset built to look like Pakistani banking (local banks, Raast, 1LINK IBFT, wallets, CNICs). "
         "The lab PC was not reachable tonight, and the Kaggle GPU queue did not start for over 25 minutes, "
         "so the run was done on a free Google Colab T4 GPU.")]

st += [P("2. The data", "h1"),
       P("Source: Kaggle dataset <i>sarimahsan/pakistan-financial-mule-network</i> (licence: MIT on the page, CC0 in "
         "its metadata). We used the <i>massive_dataset</i> folder."),
       table([["Item", "Value"],
              ["Accounts", "100,000 (each has a CNIC and a device id)"],
              ["Transfers", "1,000,000, from 1 May to 29 July 2026 (90 days)"],
              ["Institutions", "HBL, UBL, Meezan, MCB, Bank Alfalah, Standard Chartered, Wallet_A, Wallet_B"],
              ["Channels", "Raast 425,007 · 1LINK IBFT 423,151 · intrabank 149,911 · ATM 1,774 · wallet cash-out 157"],
              ["Fraud label", "is_confirmed_fraud on the transfer: 1,133 transfers (0.11%)"],
              ["Mule accounts", "2,075 across 6 patterns: layered chain 564, device ring 502, CNIC reuse 383, "
                                "fan-in/fan-out 250, smurfing 188, dormant-then-active 188"],
              ["Look-alikes (innocent)", "merchants, kameti committees, remittance receivers (188 each): "
                                         "busy but legitimate accounts that can fool a detector"]],
             [38, 132]),
       Spacer(1, 4),
       P("2.1 What we found when we checked the data first", "h2")]
st += bullets([
    "<b>Per account, the task is too easy.</b> A plain XGBoost on simple account counts separated mules from "
    "normal accounts almost perfectly (F1 0.99, AUC 1.00), because mules behave very differently in this generator "
    "(for example, the number of different people an account pays). An account-level test would not tell us anything, "
    "so the real test was done <b>per transfer</b>, which is what MEGA-PNA predicts anyway.",
    "<b>Per transfer, the task is hard.</b> Only 0.11% of transfers are fraud, and XGBoost on transfer features "
    "reached only F1 0.37 (section 5).",
    "<b>Shared identifiers are noisy.</b> About 60% of all accounts, normal ones included, share a device with "
    "someone. CNICs are almost unique except inside the 'CNIC reuse' mule groups.",
    "<b>Identifier rings do not move money to each other.</b> Members of CNIC-reuse and device-ring groups have "
    "almost no transfers between themselves; only layered chains pass money along a chain.",
])

st += [P("3. Getting the data into the model", "h1"),
       P("The official MEGA-PNA code (unchanged, the same code we use on the lab PC) reads one CSV file in the "
         "AMLworld layout. We wrote a small converter that produces exactly that layout:"),
       table([["AMLworld column", "Filled from"],
              ["Timestamp", "transfer time, as YYYY/MM/DD HH:MM (MEGA drops seconds)"],
              ["From Bank, Account", "sender institution and sender account id"],
              ["To Bank, Account", "receiver institution and receiver account id"],
              ["Amount Paid / Amount Received", "the transfer amount (PKR) in both"],
              ["Payment / Receiving Currency", "PKR"],
              ["Payment Format", "channel (raast, 1ibft, intrabank, atm, wallet_cashout)"],
              ["Is Laundering", "is_confirmed_fraud"],
              ["(not written)", "<b>CNIC and device id: left out on purpose</b>, so the model sees money flow only"]],
             [52, 118]),
       Spacer(1, 4),
       P("Rows were sorted by time, and the original transfer ids were saved in the same order so every score "
         "could later be matched back to its transfer and to the mule pattern behind it."),
       P("3.1 How the days were split", "h2"),
       P("MEGA splits by date itself: it picks two cut days so that about 60% / 20% / 20% of transfers fall in "
         "train / validation / test. On this data:"),
       table([["Part", "Days", "Transfers", "Fraud transfers"],
              ["Train", "1 May – 6 Jul (days 0–65)", "602,927", "688"],
              ["Validation", "7 Jul – 19 Jul (days 66–78)", "197,851", "331"],
              ["Test", "20 Jul – 29 Jul (days 79–89)", "199,222", "114"]],
             [28, 62, 40, 40]),
       Spacer(1, 3),
       P("The model only learns from the train days. Validation is used to choose the saved checkpoint and the alarm "
         "threshold. Test is looked at once, at the end, and never used for any decision.", "small")]

st += [P("4. The training run", "h1"),
       table([["Setting", "Value"],
              ["Model and code", "MEGA-PNA, official code (github.com/hcagri/MEGA-GNN-TMLR, commit 770a891), not modified"],
              ["Config", "configs/PNA/AML-Small-HI-MEGA-PNA.yaml (the same one we use for HI-Small)"],
              ["Batch", "4,096 transfers x 8 accumulation steps = 32,768 per update (our lab setting)"],
              ["Steps per epoch", "512"],
              ["Epochs", "24 (budget), scored on validation and test every 4 epochs"],
              ["Seed", "0 (one run)"],
              ["Kept checkpoint", "the one with the best validation F1"],
              ["Hardware", "Google Colab, 1 x NVIDIA T4 GPU, 1 data-loader worker"],
              ["Time", "about 4 min per epoch (246 s average), 1.64 h of training, ~2 min to score"],
              ["Notebook", "trace_colab_mega_pna_pakistan_synthetic_seed0.ipynb (built from the Kaggle notebook)"]],
             [38, 132]),
       Spacer(1, 6),
       P("4.1 How it learned", "h2"),
       Image(str(curve_png), width=165 * mm, height=165 * mm * 2.7 / 6.4),
       P("Figure 1. F1 on validation and test at each check. Validation F1 kept rising to the last epoch "
         "(0.593 at epoch 23), so the model was most likely still improving when the 24-epoch budget ran out. "
         "Test F1 moves around a bit (0.489 at epoch 15, 0.458 at epoch 19) because the test set has only 114 fraud "
         "transfers: a few transfers more or less change F1 noticeably.", "small"),
       table([["Epoch", "Train F1", "Validation F1", "Test F1"],
              ["0", "0.037", "0.000", "0.000"], ["3", "0.541", "0.493", "0.385"], ["7", "0.536", "0.558", "0.444"],
              ["11", "0.592", "0.581", "0.477"], ["15", "0.583", "0.582", "0.489"], ["19", "0.608", "0.590", "0.458"],
              ["23 (kept)", "-", "0.593", "0.486"]],
             [30, 40, 50, 50], bold_rows=(7,)),
       P("4.2 Scoring every transfer and checking it", "h2"),
       P("After training, our team's export script (identifier_sweep/export_mega_pna_edge_scores_from_checkpoint.py, "
         "the same one used for E3) loaded the epoch-23 checkpoint and gave a fraud score to every validation and "
         "test transfer. It first checked that all 1,000,000 transfers in MEGA's internal cache match the CSV rows "
         "(time, payer, payee and label all agree). Its own test F1 was 0.4906 against 0.4857 in the training log, "
         "and PR-AUC 0.376 against 0.369; the small gap comes from MEGA sampling neighbours at random each time "
         "it scores. Self-check: OK.")]

st += [P("5. What we compared against", "h1")]
st += bullets([
    "<b>XGBoost on transfer features</b> (no graph, no identifiers): amount, hour, channel, same-bank flag, and how "
    "many transfers and distinct counterparties the sender and receiver have. Trained on the same train days and "
    "tuned on the same validation days. Averaged over 3 seeds.",
    "<b>CNIC matching</b>: flag a transfer if its sender or receiver shares a CNIC with an account seen in a "
    "confirmed-fraud transfer during the train days (the account itself does not count). This is how banks "
    "usually link mules today.",
    "<b>Device matching</b>: the same rule with device id.",
    "<b>Union</b>: flag a transfer if MEGA-PNA flags it <i>or</i> CNIC matching (or device matching) flags it.",
])
st += [P("MEGA-PNA flags a transfer when its score is above 0.62. That cut-off was picked as the one with the best "
         "F1 on the validation days, never on test.")]

st += [P("6. Results on the 11 test days", "h1"),
       table([["Method", "F1", "Precision", "Recall", "Caught (of 114)", "False alarms"],
              ["CNIC matching", "0.000", "0.000", "0.000", "0", "5"],
              ["Device matching", "0.003", "0.001", "0.044", "5", "3,520"],
              ["XGBoost, transfer features (3 seeds)", "0.369 ± 0.008", "0.358", "0.389", "44.3", "82"],
              ["MEGA-PNA (ours), threshold 0.62 from validation", "0.490", "0.556", "0.439", "50", "40"],
              ["MEGA-PNA at MEGA's own 0.5 cut-off", "0.491", "0.531", "0.456", "52", "46"],
              ["Union: MEGA-PNA or CNIC", "0.479", "0.526", "0.439", "50", "45"],
              ["Union: MEGA-PNA or CNIC or device", "0.029", "0.015", "0.465", "53", "3,496"]],
             [62, 22, 20, 18, 26, 22], bold_rows=(4,)),
       Spacer(1, 3),
       P("Precision = of the transfers flagged, how many were really fraud. Recall = of the real fraud, how much was "
         "caught. F1 combines both (1.0 is perfect). PR-AUC (ranking quality without a cut-off): MEGA-PNA 0.38, "
         "XGBoost 0.27.", "small"),
       Image(str(bars_png), width=168 * mm, height=168 * mm * 2.6 / 6.6),
       P("Figure 2. Grey = baselines, green = our model. The false-alarm axis is logarithmic because device matching "
         "is about 90 times worse than the rest.", "small"),
       P("6.1 Which kinds of fraud it catches", "h2"),
       table([["Mule pattern behind the test fraud transfer", "Caught by MEGA-PNA", "What the pattern is"],
              ["Layered chain", "3 / 3", "money passed quickly along a chain of accounts"],
              ["Dormant then active", "40 / 85", "a quiet account suddenly receives and moves large sums"],
              ["Fan-in / fan-out", "7 / 16", "many accounts pay one account, which pays many out"],
              ["Smurfing", "0 / 8", "many small deposits kept under limits"],
              ["Kameti / remittance (look-alike side)", "0 / 2", "fraud transfers whose mule side is labelled as a look-alike"]],
             [60, 32, 78]),
       Spacer(1, 3),
       P("No test-period fraud transfer involves a CNIC-reuse or device-ring mule. That is why CNIC matching scores "
         "exactly zero here: the fraud in those 11 days comes from patterns where mules do not share identifiers "
         "with known fraud accounts. It is not proof that CNIC matching is useless in general (it does find the "
         "CNIC-reuse groups when they are active).", "small")]

st += [P("7. What the results mean", "h1")]
st += bullets([
    "<b>The model works on Pakistani-style data.</b> Trained with no changes to its settings, it beats the "
    "non-graph baseline: more fraud caught (50 vs 44) with half the false alarms (40 vs 82).",
    "<b>Identifiers did not help here.</b> CNIC matching found nothing in the test days, and adding it to the model "
    "added 5 false alarms and no catches. Device matching drowns in false alarms because ordinary people share "
    "devices. This is the same message as our E3 identifier sweep on AMLworld: when mules do not share "
    "identifiers with known fraud, the money flow is what still finds them.",
    "<b>It reads flow patterns.</b> It caught every layered chain and about half of the dormant-then-active and "
    "fan-in/fan-out cases, the patterns that are defined by how money moves.",
    "<b>Its weak spot is smurfing</b> (0 of 8): many small deposits look like normal small payments.",
])

st += [P("8. Limits and deviations (say these openly)", "h1"),
       box(bullets([
           "<b>Synthetic data.</b> The dataset is generated, not real bank data, and comes from one public author. "
           "Results show the model handles Pakistani-style transfers; they do not prove performance at a real bank.",
           "<b>One run (seed 0).</b> The lab results use 3 seeds. A Kaggle notebook for seeds 0 and 1 is queued but "
           "had not started.",
           "<b>24-epoch budget</b> instead of our lab budget (100 epochs with the early-stop rule) or the paper's "
           "400. Validation F1 was still rising at epoch 23, so more training would likely help. No early-stop rule "
           "was used.",
           "<b>Settings not tuned for this data.</b> We reused the HI-Small config as-is.",
           "<b>Hardware.</b> Run on Google Colab (T4), not the lab PC. The run and log folder names say "
           "'kaggle_t4' because the notebook was copied from the Kaggle version; the run itself was on Colab.",
           "<b>Small test set.</b> 114 fraud transfers: one more or one fewer catch moves recall by about 1 point.",
           "<b>Data format.</b> Converted to AMLworld layout: one currency (PKR), amount paid = amount received, "
           "channel used as 'payment format', seconds dropped from timestamps.",
       ]), WARN_BG)]

st += [P("9. What happened during the run (timeline, PKT)", "h1"),
       table([["Time", "Step"],
              ["Evening, 6 Dec", "Downloaded and profiled the dataset; account-level and transfer-level baseline tests"],
              ["", "Built the converter and a Kaggle notebook for 2 seeds; Kaggle GPU queue did not start"],
              ["Before 20:05", "Same notebook adapted for Google Colab (1 seed). Dataset download inside Colab returned an "
                         "empty file; fixed by downloading with kagglehub in the Colab terminal"],
              ["~20:05", "Training started (epoch 0 finished 20:10)"],
              ["21:43", "Training finished: 24 epochs, best validation F1 at epoch 23"],
              ["21:46", "All validation and test transfers scored; self-check OK"],
              ["~21:49", "Comparison with CNIC/device matching and per-pattern breakdown computed in Colab"]],
             [30, 140])]

st += [P("10. Files", "h1"),
       table([["File", "What it is"],
              ["pakistan_synthetic_test_mega_pna/TRACE_mega_pna_pakistan_synthetic_results_slide.pptx",
               "one results slide with speaker notes"],
              ["pakistan_synthetic_test_mega_pna/colab_seed0_results_read_from_terminal.txt",
               "the final numbers and the epoch curve as read from the Colab run"],
              ["pakistan_synthetic_test_mega_pna/baselines_xgboost_and_identifier_matching_on_same_split.txt",
               "output of the XGBoost and CNIC/device matching baselines"],
              ["Colab: /content/trace_work/ (results, logs, edge scores, union JSON)",
               "full run outputs and checkpoint; lost when the Colab session ends unless downloaded"]],
             [95, 75]),
       Spacer(1, 4),
       P("Not committed to GitHub yet. Data files (*.csv) are never committed.", "small")]


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Body", 8); canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 12 * mm, "TR@CE · MEGA-PNA on Pakistani synthetic data · 6 December 2026")
    canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                        bottomMargin=20 * mm, title="MEGA-PNA on Pakistani transfer data: training run report",
                        author="TR@CE team")
doc.build(st, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)

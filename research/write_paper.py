"""Typeset the technical report from research/results.json (requires reportlab)."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle

HERE=Path(__file__).resolve().parent
results=json.loads((HERE/"results.json").read_text())
paper=SimpleDocTemplate(str(HERE/"reviewlens-study.pdf"),pagesize=A4,leftMargin=50,rightMargin=50,
                        topMargin=55,bottomMargin=58,title="Cross-view product photo verification with DINOv2 and difference hashing",author="ReviewLens project")
flow=[]
ink=HexColor("#223442")
def para(text,size=10.7,leading=15.5,font="Helvetica",gap=9):
    flow.append(Paragraph(text,ParagraphStyle("body",fontName=font,fontSize=size,leading=leading,textColor=ink,spaceAfter=gap)))
def head(text): para(text,16,20,"Helvetica-Bold",9)
def table(rows,widths):
    t=Table(rows,colWidths=widths,hAlign="LEFT",repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),ink),("TEXTCOLOR",(0,0),(-1,0),white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),10),("ROWBACKGROUNDS",(0,1),(-1,-1),[HexColor("#f2f5ef"),white]),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
    flow.extend([t,Spacer(1,12)])
def rate(n,d):return f"{100*n/d:.1f}%"
def footer(c,doc):
    c.setStrokeColor(HexColor("#bac7b9"));c.line(50,41,545,41);c.setFont("Helvetica",9);c.setFillColor(ink)
    c.drawString(50,26,"ReviewLens  /  Project technical report");c.drawRightString(545,26,str(doc.page))
para("REVIEWLENS   /   APPLIED COMPUTER VISION",10,14,"Helvetica-Bold")
para("Cross-view product photo verification with DINOv2 and difference hashing",25,29,"Helvetica-Bold",16)
head("Abstract")
m=results["dinov2"]["test"];h=results["dhash"]["test"]
para(f"A customer can photograph the correct product from a different angle, while two different products can share a silhouette. We compared a frozen DINOv2-small embedding with a 64-bit difference hash for deciding which image pairs deserve human inspection. Calibration and testing used separate groups of ten COIL-20 objects. At thresholds selected on calibration data, the embedding accepted {m['tp']} of 60 same-object pairs and {m['fp']} of 540 different-object pairs in the test set. The hash accepted {h['tp']} and {h['fp']}, respectively. These observations concern controlled turntable images; a retail decision threshold requires independent customer photos.")
head("1. Verification task")
para("The input is a reference image of the purchased item and a submitted review photo. The target is physical object identity across views. In the workspace, a high embedding score produces a likely-match suggestion. Other pairs go to review. A human can record either outcome, and the system retains the original scores alongside the decision.")
head("2. Image representations")
para("DINOv2 is a self-supervised vision transformer [1]. We used the quantized ONNX export of the small model [2] on CPU. Each image is oriented using its EXIF metadata, converted to RGB, padded with black to a 224-by-224 square using bicubic resizing, and normalized with ImageNet channel statistics. We take the final-layer class token (384 dimensions), normalize it to unit length and compute cosine similarity. The encoder stays frozen.")
para("Difference hashing resizes the grayscale image to 9 by 8 pixels. Comparing neighboring intensities along each row gives 64 bits. Similarity is the fraction of corresponding bits that agree. Both methods receive the same source bytes and produce one score per pair.")
flow.append(PageBreak())
head("3. Evaluation protocol")
para("The processed Columbia Object Image Library (COIL-20) contains grayscale turntable photographs of 20 physical objects at 5-degree increments [3]. We fixed the split by object ID before scoring. Objects 1-10 form the calibration set and objects 11-20 form the test set. No task-specific training is performed. Independence from the encoder's pretraining corpus is unknown.")
para("For each split we selected view 0 as the reference and six query views per object: 15, 30, 60, 90, 120 and 180 degrees. Each query was compared to all ten references in its own split. This produces 60 same-object and 540 different-object pairs per split. Each object recurs in multiple pairs.")
para("For each method, we considered observed calibration scores and an all-review threshold. Among thresholds accepting at most 1% of different-object calibration pairs, we maximized accepted same-object pairs, then minimized false accepts, then chose the highest remaining threshold. A score equal to the threshold counts as accepted. The threshold was fixed before evaluating the held-out objects.")
head("4. Results")
rows=[["Method","Threshold","Same accepted","False accepts","Recall","False accept rate"]]
for key,label in [("dinov2","DINOv2"),("dhash","dHash")]:
    x=results[key];v=x["test"]
    rows.append([label,f"{x['threshold']:.5f}",f"{v['tp']} / 60",f"{v['fp']} / 540",rate(v["tp"],60),rate(v["fp"],540)])
table(rows,[70,70,93,85,62,105])
para("Table 1. Held-out cross-view pairs. Recall is measured over same-object pairs; false accept rate uses only different-object pairs. The 1% target applies to calibration. The hash exceeded that target on the test objects.")
head("Viewpoint sensitivity")
rows=[["Query angle"]+[str(v)+" deg" for v in results["angles"]]]
for key,label in [("dinov2","DINOv2"),("dhash","dHash")]:
    rows.append([label]+[f"{results[key]['by_angle'][str(v)]['tp']}/10" for v in results['angles']])
table(rows,[92]+[62]*6)
para("Table 2. Accepted same-object pairs at each angle. Performance did not decline monotonically with rotation. Each column covers just ten objects, so these counts should not be generalized into an angle-tolerance specification.")
flow.append(PageBreak())
head("5. Edited copies and operational use")
para("We separately tested edited copies of the ten held-out reference images. Each edit removes six pixels from each edge, increases brightness by 15%, and re-encodes at JPEG quality 72. Each edited image is paired with all ten references. The thresholds from the cross-view calibration remain fixed.")
rows=[["Method","Edits accepted / 10","Other objects accepted / 90"]]
for key,label in [("dinov2","DINOv2"),("dhash","dHash")]:
    v=results[key]["edited"];rows.append([label,str(v["tp"]),str(v["fp"])])
table(rows,[100,160,220])
para("Table 3. Results for edited references. Detecting an edited copy and recognizing an object from another viewpoint impose different demands. The hash has a useful role as a second reading for the reviewer. The application uses the embedding for its suggestion and displays both raw scores.")
head("6. Limits and next evaluation")
para("The photographs have controlled lighting and isolated backgrounds. The test contains neither genuine customer submissions nor SKU variants differing only by colour, capacity or packaging text. Repeated comparisons share objects and reference images. Zero observed false accepts for the embedding therefore cannot establish a zero operational false accept rate.")
para("A retail pilot should collect consented photos under varied lighting, label the purchased SKU independently, include visually near-identical variants, and split by SKU family. Select thresholds on a validation partition for the expected cost of false acceptance and manual review. Retain a final unseen partition and report counts by product family.")
head("Reproduction and references")
para("Run python prepare.py followed by python benchmark.py from the checkout. The asset checksums and model revision are in prepare.py. Exact thresholds, confusion counts and angle breakdowns are in research/results.json.")
for line in [
    '[1] Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193 (2023). https://arxiv.org/abs/2304.07193',
    '[2] Xenova/dinov2-small, quantized ONNX export of facebook/dinov2-small. https://huggingface.co/Xenova/dinov2-small',
    '[3] Nene, Nayar and Murase. Columbia Object Image Library (COIL-20). CUCS-005-96 (1996). https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php']:
    para(escape(line),9,12,gap=5)
paper.build(flow,onFirstPage=footer,onLaterPages=footer)

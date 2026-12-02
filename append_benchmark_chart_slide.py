import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

pptx_path = 'Performance_Optimization_LLM_Inference_Final.pptx'
prs = Presentation(pptx_path)

chart_path = 'results/syntony_benchmark.png'
if os.path.exists(chart_path):
    blank_layout = prs.slide_layouts[5] # Title Only
    slide = prs.slides.add_slide(blank_layout)
    if slide.shapes.title:
        slide.shapes.title.text = "EMPIRICAL BENCHMARK CHARTS (NVIDIA RTX 5050)"
        slide.shapes.title.text_frame.paragraphs[0].font.name = "Calibri"
        slide.shapes.title.text_frame.paragraphs[0].font.size = Pt(24)
        slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = RGBColor(29, 53, 87)
    
    slide.shapes.add_picture(chart_path, Inches(0.6), Inches(1.3), Inches(8.8), Inches(5.2))
    prs.save(pptx_path)
    print("Successfully added Slide 26 with empirical benchmark chart!")
else:
    print("Chart not found at:", chart_path)

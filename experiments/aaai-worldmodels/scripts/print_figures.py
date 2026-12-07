"""Export the editable Matplotlib SVGs at the AAAI paper's final label sizes."""

import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib


def export_print_figures(draft):
    draft = Path(draft)
    figures = re.findall(r'\\includegraphics\[width=\\(columnwidth|textwidth)\]\{(figures/[^}]+)\.pdf\}',
                         (draft / 'manuscript.tex').read_text())
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        # Match the original diagrams' DejaVu Sans metrics on every build host.
        config = ET.Element('fontconfig')
        ET.SubElement(config, 'dir').text = str(Path(matplotlib.get_data_path()) / 'fonts/ttf')
        ET.SubElement(config, 'cachedir').text = str(work / 'font-cache')
        ET.ElementTree(config).write(work / 'fonts.conf', encoding='utf-8', xml_declaration=True)
        env = dict(os.environ, FONTCONFIG_FILE=str(work / 'fonts.conf'), SOURCE_DATE_EPOCH='1794787200')
        for width, name in figures:
            svg = (draft / name).with_suffix('.svg')
            root = ET.parse(svg).getroot()
            labels = root.findall('.//{http://www.w3.org/2000/svg}text')
            if svg.stem == 'paired_effects':
                # The caption explains the asterisk. A shorter note fits under the axis.
                note = next(t for t in labels if (t.text or '').startswith('*Secondary'))
                note.text = '*Secondary shrunk bilateral forecast.'
                note.set('x', '8')
                note.attrib.pop('transform', None)
                box = root.get('viewBox').split()
                box[2] = '236'
                root.set('viewBox', ' '.join(box))
                root.set('width', '236pt')
            if svg.stem == 'masking_results':
                abbreviations = {'Motion-balanced masking': 'Motion balanced',
                                 'Motion-focused masking': 'Motion focused',
                                 'Random joint groups': 'Random groups'}
                for label in labels:
                    if label.text in abbreviations:
                        label.text = abbreviations[label.text]
            # Letter paper uses 7 inches of text and a 3/8 inch column gap.
            width_pt = 504 if width == 'textwidth' else 238.5
            min_size = math.ceil(100 * 9 * float(root.get('viewBox').split()[2]) / width_pt) / 100
            for label in labels:
                style = label.get('style', '')
                label.set('style', re.sub(r'font-size: ([\d.]+)px',
                          lambda m: f'font-size: {max(float(m[1]), min_size):g}px', style))
            ET.ElementTree(root).write(work / 'labels.svg', encoding='utf-8', xml_declaration=True)
            # Outline figure lettering while keeping curves, markers and axes vector.
            subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', work/'labels.pdf', work/'labels.svg'],
                           env=env, check=True)
            subprocess.run(['pdftocairo', '-svg', work/'labels.pdf', work/'paths.svg'], env=env, check=True)
            subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', work/'print.pdf', work/'paths.svg'],
                           env=env, check=True)
            (draft / name).with_suffix('.pdf').write_bytes((work/'print.pdf').read_bytes())

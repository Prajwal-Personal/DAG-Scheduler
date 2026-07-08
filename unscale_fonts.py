import re

with open('frontend/src/App.jsx', 'r', encoding='utf-8') as f:
    content = f.read()

def unscale_font_style(match):
    num = float(match.group(1))
    new_num = round(num / 1.5, 1)
    if new_num.is_integer():
        new_num = int(new_num)
    return f'fontSize: {new_num}'

def unscale_font_attr(match):
    num = float(match.group(1))
    new_num = round(num / 1.5, 1)
    if new_num.is_integer():
        new_num = int(new_num)
    return f'fontSize="{new_num}"'

content = re.sub(r'fontSize:\s*(\d+(?:\.\d+)?)', unscale_font_style, content)
content = re.sub(r'fontSize="(\d+(?:\.\d+)?)"', unscale_font_attr, content)

with open('frontend/src/App.jsx', 'w', encoding='utf-8') as f:
    f.write(content)

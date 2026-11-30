import html, time
def html_report(title, original_text, modern_text, english, sources, image_b64=None, entities=None, final_reading="", auto_print=False):
    e = html.escape
    img = f'<h3>Inscription image</h3><img style="max-width:100%" src="data:image/jpeg;base64,{image_b64}">' if image_b64 else ""
    ent = "".join(f"<li>{e(x['type'])}: {e(x['name'])}</li>" for x in (entities or [])) or "<li>None matched</li>"
    src = "".join(f"<li>{e(s)}</li>" for s in sources) or "<li>None</li>"
    return f"""<!doctype html><meta charset=utf-8><title>{e(title)}</title>
<style>body{{font-family:'Noto Sans Tamil',sans-serif;max-width:800px;margin:30px auto}}h1{{color:#8b1a1a}}pre{{white-space:pre-wrap;background:#f4efe6;padding:12px}}</style>
<h1>{e(title)}</h1><p>Generated: {time.strftime('%Y-%m-%d %H:%M')}</p>
{img}<h3>Recognized letters</h3><pre>{e(original_text)}</pre>{('<h3>Final reading</h3><pre>'+e(final_reading)+'</pre>') if final_reading else ''}
<h3>Modern Tamil</h3><pre>{e(modern_text)}</pre><h3>English</h3><pre>{e(english or 'Not generated')}</pre>
<h3>Entities (gazetteer match, not verified)</h3><ul>{ent}</ul><h3>Sources</h3><ul>{src}</ul><p><i>Recognition output is machine-generated and may contain errors.</i></p>{'<script>window.onload=()=>setTimeout(()=>window.print(),600)</script>' if auto_print else ''}"""

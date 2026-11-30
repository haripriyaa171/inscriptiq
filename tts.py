import io
def speak_tamil(text, lang="ta"):
    from gtts import gTTS          # needs internet + pip install gTTS
    buf = io.BytesIO(); gTTS(text=text, lang=lang).write_to_fp(buf); return buf.getvalue()

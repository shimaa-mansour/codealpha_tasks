"""Simple web chat UI built with Flask."""
from flask import Flask, jsonify, render_template_string, request

from chatbot import FAQChatbot

app = Flask(__name__)
bot = FAQChatbot()

PAGE = """
<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Internship Assistant</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:Inter,"Segoe UI",Arial,sans-serif;color:#e8f0ff;height:100vh;overflow:hidden;
       background:radial-gradient(ellipse at 50% 120%,#12439a 0%,#071a45 40%,#020817 75%)}
  main{height:100vh;max-width:900px;margin:auto;padding:22px 20px 16px;display:flex;flex-direction:column;gap:14px}
  header{text-align:center}
  .tag{font-size:11px;letter-spacing:4px;color:#4fd1e8}
  h1{font-weight:300;font-size:36px;letter-spacing:6px;margin:6px 0}
  h1 b{font-weight:800;color:#7cc4ff}
  header p{font-size:14px;color:#93a7cc}
  .card{flex:1;min-height:0;display:flex;flex-direction:column;background:#0a1a3ccc;border:1px solid #24457f;border-radius:18px;box-shadow:0 20px 60px #0008,0 0 40px #1b6fff22}
  #chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:12px}
  .msg{max-width:75%;padding:12px 16px;border-radius:16px;line-height:1.5;font-size:15px;animation:in .3s ease}
  .bot{align-self:flex-start;background:#132a58;border:1px solid #234a86;border-bottom-left-radius:4px}
  .user{align-self:flex-end;background:linear-gradient(135deg,#2563eb,#12b5d6);border-bottom-right-radius:4px}
  .typing{color:#7cc4ff;letter-spacing:4px}
  @keyframes in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
  #chips{display:flex;flex-wrap:wrap;gap:8px;padding:0 20px 14px}
  #chips button{background:transparent;border:1px solid #2c5aa0;color:#a9c8f5;border-radius:20px;padding:7px 13px;font-size:12.5px;cursor:pointer}
  #chips button:hover{background:#17386f;color:#fff}
  form{display:flex;gap:10px;padding:14px;border-top:1px solid #1d3a6e}
  input{flex:1;background:#06122d;border:1px solid #24457f;border-radius:12px;color:#fff;padding:13px 16px;font-size:15px;outline:0}
  input:focus{border-color:#4fd1e8}
  form button{border:0;border-radius:12px;padding:0 28px;color:#fff;font-weight:600;cursor:pointer;background:linear-gradient(135deg,#2563eb,#12b5d6)}
  footer{text-align:center;font-size:11px;color:#6c82ab}
</style></head>
<body><main>
  <header>
    <div class="tag">CODEALPHA AI INTERNSHIP &middot; TASK 2</div>
    <h1>INTERNSHIP <b>ASSISTANT</b></h1>
    <p>Ask a question about the CodeAlpha internship and get an instant answer.</p>
  </header>
  <section class="card">
    <div id="chat"><div class="msg bot">Hi! Ask me anything about the internship.</div></div>
    <div id="chips">
      <button type="button">What is CodeAlpha?</button>
      <button type="button">How long is the internship?</button>
      <button type="button">Do I get a certificate after the internship?</button>
      <button type="button">How do I submit my tasks?</button>
      <button type="button">What is the submission deadline?</button>
    </div>
    <form id="f"><input id="q" placeholder="Type your question..." autocomplete="off"><button>Send</button></form>
  </section>
  <footer>CodeAlpha AI Internship &middot; Task 2 &middot; Built by Shimaa Mansour</footer>
</main>
<script>
const chat=document.getElementById('chat'), f=document.getElementById('f'), q=document.getElementById('q');
function add(text,cls){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d;}
async function ask(text){
  add(text,'user');
  const wait=add('\u25cf\u25cf\u25cf','bot typing');
  let answer='Something went wrong. Please try again.';
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:text})});
    if(r.ok) answer=(await r.json()).answer;
  }catch(e){}
  setTimeout(()=>{wait.className='msg bot';wait.textContent=answer;chat.scrollTop=chat.scrollHeight;},600);
}
f.addEventListener('submit',e=>{e.preventDefault();const t=q.value.trim();if(t){q.value='';ask(t);}});
document.querySelectorAll('#chips button').forEach(b=>b.onclick=()=>ask(b.textContent));
</script></body></html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/ask", methods=["POST"])
def ask():
    question = request.get_json().get("question", "")
    return jsonify(answer=bot.get_answer(question))


if __name__ == "__main__":
    app.run(debug=True)

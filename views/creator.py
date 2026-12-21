import streamlit as st

from econlab import ui

ui.header("About the creator", "Who built EconLab.", eyebrow="About")

st.markdown(f"""
<style>
.el-creator {{display:flex; gap:2.2rem; align-items:center; flex-wrap:wrap;
  background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:1.8rem;}}
.el-creator img {{width:min(340px, 100%); border-radius:14px;
  box-shadow:0 10px 30px rgba(15,23,42,.12);}}
.el-creator .who {{flex:1; min-width:240px;}}
.el-creator h2 {{margin:0 0 .3rem 0; font-size:2rem;}}
.el-creator .role {{color:{ui.TEAL_DARK}; font-weight:600; font-size:1.1rem;}}
</style>
<div class="el-creator">
  <img src="{ui.static_url('creator.jpg')}" alt="Joseph Afolabi">
  <div class="who">
    <h2>Joseph Afolabi</h2>
    <div class="role">Economist and creator of EconLab</div>
  </div>
</div>
""", unsafe_allow_html=True)

ui.footer()

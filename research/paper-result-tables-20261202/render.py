from pathlib import Path
import re,json
p=Path(__file__).resolve().parent
pages=json.loads((p/'tables.json').read_text())
md=['# HomePlan 家庭机器人规划智能体实验结果','']
tex=[]
def esc(s):
    return ''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','↑':r'\ensuremath{\uparrow}','↓':r'\ensuremath{\downarrow}'}.get(c,c) for c in s)
def inline(s):
    return ''.join((r'\textbf{'+esc(x)+'}' if i%2 else esc(x)) for i,x in enumerate(s.split('**')))
def head(s):return r'\shortstack{'+r'\\'.join(inline(t) for t in s.splitlines())+'}'
i=0
for j,pg in enumerate(pages):
    if j:tex.append(r'\clearpage')
    tex.extend([r'\section*{'+esc(pg['title'])+'}',esc(pg['subtitle'])+r'\par\medskip'])
    md.extend(['## '+pg['title'],'',pg['subtitle'],''])
    for t in pg['tables']:
        i+=1
        md.extend([f"### 表 {i}　{t['title']}",'', '| '+' | '.join(h.replace('\n',' · ') for h in t['head'])+' |','| '+' | '.join(['---']*len(t['head']))+' |'])
        tablehead= r' & '.join(head(h) for h in t['head'])+r' \\'
        col=[]
        for k,w in enumerate(t['weights']):
            ratio=w*len(t['head'])/sum(t['weights'])
            align=r'\raggedright' if k==0 or i in (4,7) else r'\centering'
            col.append(r'>{\hsize='+f'{ratio:.5f}'+r'\hsize\linewidth=\hsize'+align+r'\arraybackslash}X')
        tex.extend([r'\noindent\begin{minipage}{\linewidth}',r'\captionof{table}{'+esc(t['title'])+r'}\label{tab:homeplan-'+str(i)+'}',r'\small\renewcommand{\arraystretch}{1.31}\setlength{\tabcolsep}{4pt}',r'\begin{tabularx}{\linewidth}{@{}'+''.join(col)+r'@{}}',r'\toprule',tablehead,r'\midrule'])
        for row in t['rows']:
            md.append('| '+' | '.join(row)+' |');tex.append(' & '.join(inline(c) for c in row)+r' \\')
        md.extend(['','表注　'+t['note'],''])
        tex.extend([r'\bottomrule\end{tabularx}',r'\par\smallskip\footnotesize '+inline(t['note']),r'\end{minipage}\par\medskip'])
    for n in pg['notes']:
        md.extend([n,'']);tex.append(r'\noindent '+inline(n)+r'\par\medskip')
(p/'paper-tables.md').write_text('\n'.join(md),encoding='utf8')
doc=r'''\documentclass[UTF8,10pt,a4paper,fontset=fandol]{ctexart}
\usepackage[left=18mm,right=18mm,top=18mm,bottom=19mm]{geometry}
\usepackage{booktabs,array,tabularx,caption,fancyhdr}
\setlength{\headheight}{14pt}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small HomePlan}\fancyhead[R]{\small 家庭机器人规划智能体实验结果}\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\captionsetup{labelfont=bf,font=small,skip=5pt}
\setlength{\parindent}{0pt}\setlength{\emergencystretch}{2em}
\begin{document}
'''
(p/'paper-tables.tex').write_text(doc+'\n'.join(tex)+'\n\\end{document}\n',encoding='utf8')

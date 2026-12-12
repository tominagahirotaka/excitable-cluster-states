"""Report unrestricted full-state checks, including within-group residuals."""
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from three_cluster_stability import ROOT
out=ROOT/'analysis/three_basin_full100';rows=[]
for index in (3,2):
    for tol in ('2e-12','2e-10'):
        folder=f'point{index:02d}_tol{tol}'
        rr=json.loads((out/folder/'results.json').read_text())
        assert len(rr)==2
        rows.extend(dict(r,folder=folder) for r in rr)
agree=all(all(c['status']==r['reduced_outcome'] for c in r['checkpoints']) for r in rows)
opposite=all({r['checkpoints'][-1]['status'] for r in rows if r['index']==i and r['rtol']==tol}=={'rest','cycle'}
             for i in (2,3) for tol in (2e-12,2e-10))
maxrms=max(max(r['checkpoints'][-1]['tail_group_rms_max']) for r in rows)
fig,axes=plt.subplots(2,1,figsize=(9,7))
# Fig. 5 (2026-11-03): both panels from fig5_fine.npz (fig5_fine_resample.py: the plotted windows integrated again
# from stored states, output every 0.01; earlier versions joined the stored samples, 0.38 and 0.5 apart).
# Upper panel: R_a(t) of each group at the K of the lower panel (point02), in the colors of the lower panel; the
# other K is compared in rms_other_k of summary.json.
fine=np.load(out/'fig5_fine.npz');fine_info=json.loads((out/'fig5_fine.json').read_text())
for g,n in enumerate((34,33,33)):
    axes[0].semilogy(fine['upper02_t'],fine['upper02_rms'][g],label=f'Group {g+1} ({n})',lw=1.2)
rms_other_k=dict(K=next(r['K'] for r in rows if r['index']==3),max_factor=fine_info['upper']['other_k_max_factor'])
axes[0].set(xlabel='Time (arbitrary units)',ylabel=r'Within-group RMS distance $R_a(t)$',
            title='Initial transverse perturbation, positive side')
axes[0].legend(fontsize=8,ncol=3);axes[0].grid(alpha=.2)
for g,n in enumerate((34,33,33)):
    axes[1].plot(fine['lower_t'],fine['lower_xmean'][g],label=f'Group {g+1} ({n})',lw=1.2)
axes[1].set(xlabel='Time relative to final checkpoint (arbitrary units)',ylabel='Group mean x')
axes[1].legend(fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01))
axes[1].set_title('Final oscillation',pad=30)  # K is given in the caption (2026-11-03)
axes[1].grid(alpha=.2)
fig.tight_layout()
for ext in ('png','svg','pdf'):fig.savefig(out/f'full_state_check.{ext}',dpi=180)
plt.close(fig)
names={'rest':'同期静止','cycle':'3群周期振動','unresolved':'未解決'}
table=''
for r in rows:
    a,b=r['checkpoints'];err=b['rest_error'] if b['status']=='rest' else b['full_parent_error']
    estr='—' if err is None else f'{err:.2e}'
    table+=f'<tr><td>{r["K"]:.12f}</td><td>{r["rtol"]:.0e}</td><td>{r["sign"]:+d}</td><td>{r["first"]} → {r["second"]}</td><td>{names[a["status"]]} → {names[b["status"]]}</td><td>{estr}</td><td>{max(b["tail_group_rms_max"]):.2e}</td></tr>'
sources=['scripts/three_basin_full100.py','scripts/report_three_full100.py','scripts/three_cluster_stability.py']
summary=dict(all_match_reduced=agree,opposite_sides=opposite,cases=len(rows),
    max_final_tail_group_rms=maxrms,rms_other_k=rms_other_k,results=rows,
    sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
(out/'summary.json').write_text(json.dumps(summary,indent=2))
conclusion=('追加した二つのKについて、群内同期を強制しない100素子の計算でも、一方側は同期静止へ、反対側は安定な3クラスター周期振動へ向かった。全200状態に対する判定が二精度・時間延長で縮約系と一致した。'
            if agree and opposite else '全100素子試験の結果は表のとおり。縮約系との完全一致は得られておらず、一般化は保留する。')
html=r'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>検証7：全100素子での両側試験</title>
<script>window.MathJax={tex:{inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']]}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>body{max-width:1150px;margin:32px auto;padding:0 22px;font-family:system-ui,sans-serif;line-height:1.85;color:#203040}table{border-collapse:collapse;width:100%;font-size:.8rem}th,td{border:1px solid #ccd4da;padding:6px;text-align:right}th{background:#edf2f6}img{width:100%}.note{background:#eef5fa;padding:16px;border-left:4px solid #35769b}pre{white-space:pre-wrap;background:#f3f5f7;padding:16px}</style></head><body>
<h1>検証7：群内の一致を崩しても行き先は保たれるか</h1><p>2026-09-16 ／ 枝C、追加2点のK</p>
<p class="note">CONCLUSION これは、調べた初期状態の近傍では縮約系の行き先が群内同期の強制による結果ではないことを支持する。ただし、全初期条件からの到達確率や、全200次元の吸引域境界形状を決めたわけではない。</p>
<h2>1. 何を変更したか</h2>
<p><a href="three_basin_other_k.html">検証6</a>は6つの群代表状態を積分した。今回は100個の \(x_i\) と100個の \(y_i\) を個別に進め、平均場は100素子から毎回計算する。群内で状態を揃え直す操作は一切行わない。</p>
\[
\dot x_i=(x_i-x_i^3/3-y_i)/\epsilon+K(\bar x-x_i),\quad
\dot y_i=\epsilon(x_i+\beta-\gamma y_i),\quad
\bar x=\frac1{100}\sum_{j=1}^{100}x_j.
\]
<p>\(i=1,\ldots,100\)、状態は \(x_i,y_i\)、\((\epsilon,\beta,\gamma)=(0.3,0.7,0.5)\)。結合強度は \(K=-0.181908587872\)、\(-0.181404402124\)。時間は任意単位である。初期の群サイズは34、33、33で、ラベルは診断用にのみ保持した。</p>
\[
Z(0)=L\!\left(z_s(0)\pm10^{-6}v_u\right)+\xi,\qquad
\xi_j\sim{\cal N}(0,10^{-16}),\quad j=1,\ldots,200 .
\]
<p>\(z_s\) は6状態の不安定周期解、\(v_u\) は6次元Euclidノルム1の不安定固有方向、\(L\) は各代表を34・33・33素子へ複製する写像。従って複製後の200次元で摂動ノルムを1に再規格化していない。追加摂動 \(\xi\) の各座標の標準偏差は1e-8。NumPy default_rng、seed=20260921の同じ200成分を両符号・両K・両精度で使った。各群平均を零にする加工はしておらず、集団方向にも小さい成分がある。これは初期状態への摂動で、時間発展に雑音を加えた確率微分方程式ではない。</p>
<p>独立なのは一つの乱数ベクトル内の各成分であり、8条件を8個の独立な乱数標本とは数えない。異なる初期状態4通りを、それぞれ二精度で積分した。</p>
<h2>2. 数値方法と全状態での判定</h2>
<p>DOP853、相対許容誤差2e-12と2e-10、絶対許容誤差はその1/100、最大ステップ0.15。検証6と同じ終端7000→11000、および24000→36000を使用した。延長は前の終状態から継続。各区間の初めの不安定軌道2周期を201点、最後の200時間を401点（間隔0.5）保存し、これと別に上向き断面の全イベント状態を記録した。入力複製状態上で全系右辺と縮約右辺の一致を確認した。</p>
<p>断面は「初期第1群の34素子の平均xが0を上向きに通過する」と定義する。同期静止は、全200状態の同期固定点からの最大絶対差が1e-8未満、かつ全速度の最大絶対値が1e-10未満の場合。</p>
<p>3群振動は、最後の200時間内に6回以上の断面交差があり、直近6点の<strong>全200状態</strong>が複製した既知親周期断面状態と最大絶対差1e-7未満で一致し、直近5組の連続交差差も1e-7未満の場合とした。群平均だけが一致して群内に分裂が残る状態は、この基準では受理しない。いずれも有限時間の数値的収束判定である。</p>
<h2>3. 結果と群内のばらつき</h2>
\[
S_a(t)=\sqrt{\frac1{n_a}\sum_{i\in G_a}
 \left[(x_i-\bar x_a)^2+(y_i-\bar y_a)^2\right]}.
\]
<p>\(G_a\) は初期群aのラベル集合、\(n_a\) はその素子数、\(\bar x_a,\bar y_a\) はその時点の群平均。最初の \(S_a\) は約1.34e-8、1.56e-8、1.60e-8で、群内の一致は実際に崩れている。表の最終群内RMSは最後の200時間の保存点における全3群の最大値であり、連続時間全点の厳密な上限ではない。</p>
<table><tr><th>K</th><th>相対誤差</th><th>符号</th><th>終端</th><th>行き先</th><th>全状態誤差</th><th>最終群内RMS</th></tr>TABLE</table>
<p>全状態誤差は、静止行では固定点との差、振動行では既知親周期軌道との断面差。最終群内RMSの全条件最大は MAXRMS であり、倍精度の丸め誤差水準である。数値出力の0を実数の意味での厳密な同期証明とは扱わない。</p>
<figure><img src="../analysis/three_basin_full100/full_state_check.png" alt="群内摂動の初期変動と最終3群振動"><figcaption>上：振動へ戻る側での初期2周期の群内RMS最大値。瞬間的な増大・減少はそのまま示し、単調減少を仮定しない。下：分岐点に近い方のKで、時間36000直前の群平均x。図は群平均だが、判定には全200変数を使用した。上図と最終窓の間の未保存区間を線で補間していない。</figcaption></figure>
<h2>4. 結論の範囲</h2>
<p>今回の8計算条件は、特定の初期状態を群同期部分空間から少し外しても、縮約系で観測した行き先が保たれるかを検証したもの。前回までのFloquet内部安定性と整合する。しかし、一般の大きな摂動、別の乱数方向・位相・人口比、吸引域の体積・出現確率、フラクタル性を調べたわけではない。</p>
<p>全100素子での両側試験と、全空間で境界そのものを二分探索・追跡することは別である。後者は未実施。周期枝間の平方根距離則を、吸引域幅の平方根則へ読み替えない。原稿本文の中心的主張は変更していない。</p>
<h2>5. 再現と記録</h2>
<pre>python scripts/three_basin_full100.py --index 3 --rtol 2e-12
python scripts/three_basin_full100.py --index 3 --rtol 2e-10
python scripts/three_basin_full100.py --index 2 --rtol 2e-12
python scripts/three_basin_full100.py --index 2 --rtol 2e-10
python scripts/report_three_full100.py
node scripts/check_report_mathjax.cjs reports/three_basin_full100.html</pre>
<p>入力：analysis/three_doubled_branch/confirmed_sign1_tol2e-12 のpoint02・03周期軌道と親軌道、およびanalysis/three_basin_other_kの高精度設定。出力：analysis/three_basin_full100内のsetup.npz（実際の乱数ベクトル）、初期・終状態、群内RMS、全断面状態、各判定。過去データは削除せず専用ディレクトリへ保存。同名再実行はその派生出力を再生成する。</p>
<p><a href="../analysis/three_basin_full100/summary.json">全結果・設定・ソースハッシュ</a> ／ <a href="../scripts/three_basin_full100.py">計算コード</a> ／ <a href="../scripts/report_three_full100.py">図・HTML生成コード</a></p>
<p>MathJax設定と区切りを自動検査。実ブラウザでの描画は未検査。MathJax読込にはネット接続が必要。</p></body></html>'''
(ROOT/'reports/three_basin_full100.html').write_text(html.replace('CONCLUSION',conclusion).replace('TABLE',table).replace('MAXRMS',f'{maxrms:.3e}'),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))

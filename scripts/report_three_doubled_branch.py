"""Japanese report: unstable doubled branch on the stable side of C's flip."""
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from three_cluster_stability import ROOT

O=ROOT/'analysis/three_doubled_branch'
fine=json.loads((O/'confirmed_sign1_tol2e-12/results.json').read_text())
coarse=json.loads((O/'confirmed_sign1_tol2e-10/results.json').read_text())
negative=json.loads((O/'confirmed_sign-1_tol2e-12/results.json').read_text())
critical=json.loads((O/'confirmed_sign1_tol2e-12/critical.json').read_text())
dense=json.loads((O/'dense_sign1_tol2e-12/results.json').read_text())  # 20 auxiliary coordinates 0.002-0.12 (2026-10-24)
validation=json.loads((O/'independent/results.json').read_text())
identity=json.loads((ROOT/'analysis/three_doubled_fixed_k_identity/summary.json').read_text())
kc=critical['K']
assert len(fine)==len(coarse)==len(negative)==6 and len(validation)==3
assert all(row['valid_same_orbit'] for row in identity['rows'])
for row in fine+coarse+negative+dense:
    assert row['primitive_doubled'] and not row['stable'] and row['K_minus_Kc']<0
    assert row['collective_max']>1 and max(row['internal_max'])<1
diff=dict(K=max(abs(a['K']-b['K']) for a,b in zip(fine,coarse)),
          period=max(abs(a['period']-b['period']) for a,b in zip(fine,coarse)),
          multiplier=max(abs(a['max_all']-b['max_all']) for a,b in zip(fine,coarse)))
def save(fig,name):
    fig.tight_layout()
    for ext in ('png','svg','pdf'):fig.savefig(O/f'{name}.{ext}',dpi=190)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(8.5,5))
assert len(dense)==20 and all(any(abs(d['K']-f['K'])<1e-11 for d in dense) for f in fine)
left=min(r['K'] for r in dense)-.0005
ax.plot([left,kc],[0,0],color='tab:blue',lw=2,label='Parent periodic orbit: stable')
ax.plot([kc,-.180],[0,0],color='tab:blue',ls='--',lw=2,label='Parent periodic orbit: unstable')
ax.scatter([r['K'] for r in dense],[r['amplitude_coordinate'] for r in dense],
           facecolors='none',edgecolors='tab:red',s=45,label='Unstable doubled orbit')
ax.axvline(kc,color='gray',ls=':',label='Collective multiplier = -1')
ax.set(xlabel='K',ylabel='Auxiliary half-return coordinate a',
       title='Branch C: doubled solutions lie on the parent-stable side')
ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
ax.set_title('Branch C: doubled solutions lie on the parent-stable side',pad=44)
ax.grid(alpha=.2);save(fig,'subcritical_branch')

d=np.load(O/'confirmed_sign1_tol2e-12/point04.npz')
t,z=d['t'],d['z'];T=float(d['w'][-1])
fig,axes=plt.subplots(2,1,figsize=(8.5,6))
for g,n in enumerate(d['sizes']):axes[0].plot(t/T,z[g],label=f'Group {g+1}: {n}',lw=1.2)
axes[0].legend(fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01))
axes[0].set(xlabel='Time / doubled period',ylabel='x')
delta=np.max(abs(z[:,2000:]-z[:,:2001]),axis=0)
axes[1].plot(t[:2001]/T,delta,color='tab:red')
axes[1].set(xlabel='Time / doubled period',ylabel='Max state difference after half a period')
for ax in axes:ax.grid(alpha=.2)
save(fig,'not_a_repeated_parent')

table=''.join(f'<tr><td>{r["amplitude_coordinate"]:.3f}</td><td>{r["K"]:.9f}</td>'
 f'<td>{r["period"]:.8f}</td><td>{r["period_ratio"]:.7f}</td><td>{r["max_all"]:.6f}</td></tr>'
 for r in fine)
vtable=''.join(f'<tr><td>{r["amplitude_coordinate"]:.3f}</td><td>{r["radau_return"]:.2e}</td>'
 f'<td>{r["radau_collective_max"]:.6f}</td><td>{r["full100_tangent_error"]:.2e}</td>'
 f'<td>{r["parent"]["max_all"]:.6f}</td></tr>' for r in validation)
sources=['scripts/shoot_three_doubled_branch.py','scripts/validate_three_doubled.py','scripts/compare_doubled_signs_fixed_k.py','scripts/report_three_doubled_branch.py','scripts/three_cluster_stability.py']
summary=dict(critical=critical,precision_difference=diff,points=len(fine)+len(negative),
             local_interpretation='Numerical evidence for a subcritical period-doubling bifurcation of branch C.',
             fixed_K_identity=str((ROOT/'analysis/three_doubled_fixed_k_identity/summary.json').relative_to(ROOT)),
             max_fine_return=max(r['return_error'] for r in fine+negative),
             max_fine_neutral_error=max(r['neutral_error'] for r in fine+negative),
             max_full100_tangent_error=max(r['full100_tangent_error'] for r in validation),
             source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
(O/'verification_summary.json').write_text(json.dumps(summary,indent=2))
links=''.join(f'<li><a href="../{p}">{p}</a></li>' for p in sources)
html=r'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>検証2：3 Clusterの不安定周期2倍枝</title>
<script>window.MathJax={tex:{inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']]}};</script><script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>body{max-width:1020px;margin:2rem auto;padding:0 1rem;font-family:system-ui,sans-serif;line-height:1.85;color:#182530}h2{margin-top:2rem}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:.55rem;border:1px solid #ccc;text-align:right}th:first-child,td:first-child{text-align:left}img{max-width:100%}figure{margin:1.5rem 0}figcaption{font-size:.94rem}.note{background:#f1f6f9;border-left:4px solid #367696;padding:1rem}pre{overflow:auto;background:#f5f5f5;padding:1rem}</style></head><body>
<h1>検証2：元の周期解の安定側に、不安定な周期2倍枝を確認</h1><p>2026-09-15。対象は人口34：33：33の3 Cluster枝Cの弱結合側に限定。</p>
<div class="note"><p><strong>結果：</strong>元の周期解がまだ安定な側に、約2倍の周期を持つ不安定な3 Cluster周期解が見つかった。周期2倍解は分岐点へ近づくにつれて元の解へ接近し、周期比は2へ近づく。半周期では全状態が戻らないため、元の周期解を単に2周した解ではない。</p>
<p>これらは、この枝の<strong>亜臨界の周期倍分岐</strong>を支持する数値的証拠である。解析的な正規形係数や、全域的な吸引域構造を証明したわけではない。</p></div>
<h2>1. 対象と分岐点</h2>
<p>標準パラメータ\((\varepsilon,\beta,\gamma,N)=(0.3,0.7,0.5,100)\)、人口34：33：33。素子状態\(x_i,y_i\)は</p>
\[\dot x_i=\frac{x_i-x_i^3/3-y_i}{\varepsilon}+K(\bar x-x_i),\qquad
\dot y_i=\varepsilon(x_i+\beta-\gamma y_i),\qquad \bar x=\frac1N\sum_i x_i\]
<p>に従う。時間はモデルの任意単位。3群代表系の人口比は\((0.34,0.33,0.33)\)。元の周期枝の集団実Floquet乗数が−1となる点を再精密化し、</p>
\[K_{\mathrm{PD}}\simeq-0.181235358589,\qquad T_{\mathrm{p}}(K_{\mathrm{PD}})\simeq18.932587744\]
<p>を得た。ここで\(T_{\mathrm{p}}\)は元の周期枝の周期、\(K_{\mathrm{PD}}\)は今回の局所周期倍分岐点であり、既存の同期固定点の局所境界\(K_1\)とは異なる。</p>
<h2>2. 周期2倍枝の数値結果</h2>
<table><thead><tr><th>補助座標a</th><th>K</th><th>周期2倍解の周期</th><th>元の周期との比</th><th>全系最大非自明 |μ|</th></tr></thead><tbody>__TABLE__</tbody></table>
<p>すべて元の周期解が安定な\(K&lt;K_{\mathrm{PD}}\)側にあり、周期2倍解の主要集団乗数は1より大きい。群内分裂モードの乗数はすべて絶対値1未満である。従って、確認した周期2倍解は集団方向に不安定であり、通常の時間積分で引き寄せられる安定アトラクターではない。</p>
<figure><img src="../analysis/three_doubled_branch/subcritical_branch.png" alt="安定側に伸びる不安定周期2倍枝"><figcaption>図1：横軸K、縦軸は半周期非帰還を指定する補助座標a。赤の白抜きは、一方の上向き断面表示で追跡した不安定周期2倍解。青線は元の周期枝の局所的な安定・不安定部分を表す。同期固定点はこの図に含めていない。</figcaption></figure>
<p>正負の補助座標から得た解を同じ物理分枝として扱ってよいかを、K=−0.1813、−0.182、−0.184、−0.187で固定して再検査した。各Kで両方の保存解から独立に射撃補正し、一周期内のもう一つの上向き断面へ時間移動すると、クラスター交換なしで同じ状態へ一致した。高精度計算における周期差は最大3.99×10⁻¹²、断面距離は最大2.88×10⁻¹²、全周期の最大距離は6.81×10⁻¹¹だった。33素子群同士を交換すると断面距離は0.81以上となる。従って正負の系列は二本の物理分枝ではなく、一つの周期2倍軌道の二つの上向き断面表示である。二断面間隔は周期の約0.5005--0.5051で厳密な半周期ではないため、同じKで補助座標の大きさは正負で完全には一致しない。</p>
<p>例えばa=0.016では、K≈−0.181404402、周期≈37.85864448、元の周期≈18.92413454、最大非自明乗数≈1.068894である。同じKの元の周期解は最大非自明乗数≈0.983199で安定だった。</p>
<p>最小の正座標a=0.004では、周期比は約2.0000344、\(K-K_{\mathrm{PD}}\)は約−0.00001062、主要乗数は約1.004265である。正負の小さいaで\((K-K_{\mathrm{PD}})/a^2\)は負となり、約−0.66に近い値を得た。これは局所枝の向きを示す補助的な数値指標であり、座標に依存するため標準的な正規形係数そのものとは呼ばない。</p>
<h2>3. 「元の解を2周しただけ」をどう除外したか</h2>
<p>3群の全代表状態を\(z=(x_1,x_2,x_3,y_1,y_2,y_3)\)、時間Tの流れを\(\Phi_T\)とする。未知量を6状態・周期T・結合Kの合計8変数として、</p>
\[\Phi_T(z;K)-z=0,\qquad x_1=0,\qquad
q^\mathsf{T}\bigl[\Phi_{T/2}(z;K)-z\bigr]=a\ne0\]
<p>を解いた。qは分岐点の臨界固有ベクトルを断面接平面へ射影・正規化して固定した方向であり、aはこの非帰還の射影量。aは振動振幅でもCluster内標準偏差でもない。元の周期解を2周するだけなら半周期の状態差は0なので、最後の条件を満たせない。</p>
<figure><img src="../analysis/three_doubled_branch/not_a_repeated_parent.png" alt="周期2倍波形と半周期後の非零状態差"><figcaption>図2：a=0.064、K≈−0.183920074。上は3群のx波形、下は6状態の半周期後との差の最大絶対値。半周期後の差は明確に非零で、全周期後の帰還誤差は約2.1×10⁻¹³。各群は一つの周期中に2回の発火を示すが、2回が完全な繰り返しではない。</figcaption></figure>
<p>独立監査で1周期の上向き断面交差が2回、半周期非帰還&gt;10⁻⁴、周期全体での3群の分離を確認した。周期内の異なる群の最大距離は十分大きく、群合体による見かけの周期変化ではない。</p>
<h2>4. 精度・独立手法・100素子での検証</h2>
<table><thead><tr><th>a</th><th>Radau帰還誤差</th><th>Radau主要集団乗数</th><th>全100素子の接ベクトル誤差</th><th>同じKの元の周期枝の最大 |μ|</th></tr></thead><tbody>__VALIDATION__</tbody></table>
<p>射撃rtolを2×10⁻¹⁰から2×10⁻¹²へ変更した正座標6点で、最大K差は __DK__、最大周期差は __DT__、最大主要乗数差は __DM__だった。負座標6点も高精度で探索し、同じ側に不安定枝が伸びることを確認した。</p>
<p>さらに3点で独立積分法Radauを用い、周期帰還・半周期非帰還・集団と内部の乗数を照合した。集団不安定固有ベクトルを100素子の200変数へ展開し、元の全系の変分方程式を直接積分したところ、一周期後の増幅が縮約系の主要乗数と一致した。これは線形摂動の検証であり、有限振幅の摂動後の行き先を新たに計算したものではない。</p>
<h2>5. なぜ「亜臨界」と解釈するのか</h2>
<p>元の周期枝はKを増やすと安定性を失う。その手前の安定側に不安定な周期2倍枝があり、分岐点へ接近すると半周期差が小さくなり、周期比が2に近づく。この局所的な枝の配置が亜臨界の周期倍分岐を支持する。</p>
<p><a href="three_flip_outcome.html">検証1</a>では、安定性喪失後の局所摂動から安定周期2倍運動へは移らず、同期固定点へ収束した。後続の<a href="three_basin_bisection.html">局所二分探索</a>と<a href="three_basin_full100.html">全100素子試験</a>では、検査した近傍で不安定周期軌道の両側が静止と安定3群振動へ分かれることを確認した。ただし、全ベイスン境界の同定ではない。</p>
<h2>6. 方法と限界</h2>
<ul><li>分岐点：元の周期解を射撃補正し、集団乗数−1の条件をBrent法で解いた。Kの探索区間は[−0.18125,−0.18115234375]、求根xtol=5×10⁻¹⁴。表示桁は数値精密化の結果であり、厳密な区間保証ではない。</li>
<li>拡張射撃：DOP853で状態・状態変分・K感度を同時積分。最大ステップ0.04、rtol=2×10⁻¹⁰または2×10⁻¹²、atol=rtol/100。全周期帰還、断面、非零半周期射影のJacobianを構成して減衰Newton法で補正。a=±0.004,±0.008,±0.016,±0.032,±0.064,±0.1。</li>
<li>全周期監査：既存3群監査を期待交差数2で使用。DOP853、最大ステップ0.03、rtol=射撃rtol/10、atol=射撃rtol/1000、4001点。帰還&lt;10⁻⁷、中立誤差&lt;10⁻⁶、接ベクトル誤差&lt;10⁻⁶、群間距離と振幅&gt;10⁻⁴、半周期非帰還&gt;10⁻⁴。</li>
<li>全系の次元：6次元集団ブロックと、人口nの群ごとに(n−1)重の2次元内部ブロックを用い、全200次元をカバーした。</li>
<li>独立Radau：rtol=2×10⁻¹¹、atol=2×10⁻¹³、最大ステップ0.03。全100素子の状態と接ベクトルはDOP853、rtol=2×10⁻¹²、atol=2×10⁻¹⁴、最大ステップ0.03で一周期積分した。</li>
<li>今回の数値的な局所枝の証拠は、解析的な正規形係数計算や数学的な存在証明とは区別する。より遠方での折返し、周期2倍枝の安定化、他の人口比、ベイスン境界の大域構造は未調査。</li>
<li>予備出力では補助座標と物理的振幅のメタデータ名が混同されていたため、両者を分けて再生成した。confirmed_で始まる出力を正本とし、予備データは削除していない。修正は座標の表示名であり、運動方程式や射撃条件を変更したものではない。</li></ul>
<h2>7. 記録と再現ファイル</h2><ul>__LINKS__</ul>
<p><a href="../analysis/three_doubled_branch/verification_summary.json">検証要約・ソースhash</a> ／ <a href="../analysis/three_doubled_branch/confirmed_sign1_tol2e-12/results.json">高精度の正座標枝</a> ／ <a href="../analysis/three_doubled_branch/confirmed_sign-1_tol2e-12/results.json">負座標枝</a> ／ <a href="../analysis/three_doubled_branch/independent/results.json">独立検証</a></p>
<pre><code>python scripts/shoot_three_doubled_branch.py --rtol 2e-12
python scripts/shoot_three_doubled_branch.py --rtol 2e-10
python scripts/shoot_three_doubled_branch.py --rtol 2e-12 --sign -1
python scripts/validate_three_doubled.py
python scripts/compare_doubled_signs_fixed_k.py
python scripts/report_three_doubled_branch.py
node scripts/check_report_mathjax.cjs reports/three_doubled_branch.html</code></pre>
<p>原稿の中心的解釈は変更せず、局所分岐の数値結果を研究記録に追加した。数式表示にはMathJaxのCDN接続が必要で、図・計算結果はローカル保存。</p>
</body></html>'''
for key,val in {'__TABLE__':table,'__VALIDATION__':vtable,'__LINKS__':links,
                '__DK__':f'{diff["K"]:.2e}','__DT__':f'{diff["period"]:.2e}','__DM__':f'{diff["multiplier"]:.2e}'}.items():
    html=html.replace(key,val)
(ROOT/'reports/three_doubled_branch.html').write_text(html,encoding='utf-8')
print(json.dumps(summary,indent=2))

"""Build the basin-bisection report without modifying integration data."""
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from three_cluster_stability import ROOT

out=ROOT/'analysis/three_basin_bisection'
sets={}
for tol in ('2e-12','2e-10'):
    path=out/f'tol{tol}'
    rows=json.loads((path/'trials.json').read_text())
    brackets=json.loads((path/'brackets.json').read_text())
    assert len(brackets)==16 and len(rows)==18
    assert all(r['status']!='unresolved' for r in rows)
    sets[tol]=(rows,brackets)
fine,brackets=sets['2e-12'];coarse,cb=sets['2e-10']
best=min(fine,key=lambda r:r['min_section_distance'])
setup=np.load(out/'tol2e-12/setup.npz')
T=float(setup['saddle'][-1]);mu=max(abs(setup['eigenvalues']))
rate=float(np.log(mu)/T)
checks=json.loads((out/'tol2e-13/trials.json').read_text())
assert len(checks)==2
assert checks[0]['status']=='rest' and checks[1]['status']=='cycle'
assert all(len(r['checkpoints'])==2 and r['checkpoints'][0]['status']==r['checkpoints'][1]['status'] for r in checks)
trace=np.load(out/f'tol2e-12/{best["label"]}.npz')
t,dist=trace['t'],trace['distances']
fits=[]
for lower,upper in ((1e-7,1e-3),(1e-8,1e-4),(1e-6,1e-3)):
    for parity in (0,1):
        mask=(np.arange(len(t))%2==parity)&(t>t[np.argmin(dist)])&(dist>lower)&(dist<upper)
        slope,intercept=np.polyfit(t[mask],np.log(dist[mask]),1)
        fits.append(dict(lower=lower,upper=upper,parity=parity,n=int(mask.sum()),slope=float(slope)))
overlap=max(brackets[-1]['lo'],cb[-1]['lo'])<=min(brackets[-1]['hi'],cb[-1]['hi'])
assert overlap
fig,ax=plt.subplots(figsize=(9,5))
for label in ('endpoint_low','mid03','mid07',best['label']):
    d=np.load(out/f'tol2e-12/{label}.npz')
    ax.semilogy(d['t'],d['distances'],'.',ms=3,label=label)
ax.axhline(1e-3,color='gray',ls=':',label='Departure threshold (descriptive)')
ax.set(xlabel='Time (arbitrary units)',ylabel='Distance to the two saddle section points',
       xlim=(0,1500))
ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
for ext in ('png','svg','pdf'):fig.savefig(out/f'section_approach.{ext}',dpi=180)
plt.close(fig)
table=''.join(f'<tr><td>{r["label"]}</td><td>{r["a"]:.12g}</td><td>{"静止" if r["status"]=="rest" else "3群振動"}</td><td>{r["min_section_distance"]:.3e}</td><td>{r["departure_time"]:.2f}</td></tr>' for r in fine)
stats=dict(final_fine_bracket=brackets[-1],final_coarse_bracket=cb[-1],
           overlap=overlap,best=best,unstable_exponent=rate,
           predicted_time_per_halving=float(np.log(2)/rate),
           endpoint_checks=checks,exploratory_growth_fits=fits)
sources=['scripts/three_basin_bisection.py','scripts/report_three_bisection.py',
         'scripts/three_cluster_stability.py']
stats['sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
(out/'summary.json').write_text(json.dumps(stats,indent=2))
html=r'''<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>検証4：吸引域境界の二分探索</title>
<script>window.MathJax={tex:{inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']]}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>body{max-width:1050px;margin:32px auto;padding:0 22px;font-family:system-ui,sans-serif;line-height:1.85;color:#203040}h1,h2{line-height:1.4}table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{border:1px solid #ccd4da;padding:7px;text-align:right}th{background:#edf2f6}img{width:100%}.note{background:#eef5fa;padding:16px;border-left:4px solid #35769b}pre{white-space:pre-wrap;background:#f3f5f7;padding:16px}a{color:#165d95}</style></head><body>
<h1>検証4：境界付近の軌道は不安定周期解へ近づくか</h1>
<p>2026-09-15 ／ 特定K・人口比・初期状態直線の数値検証</p>
<p class="note">不安定周期解から安定方向へずらした初期状態の直線上で、同期静止と3群振動の吸引域を二分探索した。二つの積分精度で最終区間が重なった。探索中に得た軌道の最小断面距離は BESTDIST であり、不安定周期解への接近を確認した。境界の厳密な証明や大域的なフラクタル性の判定ではない。</p>
<h2>1. 何を新しく調べたか</h2>
<p><a href="three_doubled_basin_sides.html">前回の両側試験</a>は、不安定周期解を中心とする直線で行き先を比較した。今回は、安定固有方向へ0.001ずらした位置を直線の中心にした。周期軌道そのものを初期状態にせず、そこから離れた点から近づくかを試す。</p>
\[
z(0;a)=z_{\rm s}(0)+10^{-3}v_{\rm st}+a v_{\rm u},
\qquad -10^{-4}\leq a\leq10^{-4}.
\]
<p>\(z=(x_1,x_2,x_3,y_1,y_2,y_3)\) は3群の代表状態、\(z_{\rm s}\) は不安定周期2倍解、\(v_{\rm u}\) は不安定乗数2.357972811の右固有ベクトル、\(v_{\rm st}\) は集団安定乗数約0.000238095の右固有ベクトル。それぞれEuclidノルム1とし、最大絶対成分を正とした。安定固有方向は安定多様体の接方向であって、多様体そのものではない。従って \(a=0\) が境界になるとは仮定しない。</p>
<p>標準モデル・時間の任意単位は<a href="three_doubled_basin_sides.html">前回のモデル定義</a>と同じ。局所パラメータ \((\epsilon,\beta,\gamma)=(0.3,0.7,0.5)\)、\(K=-0.183920073762\)、人口34:33:33、\(N=100\) に対応する6次元の群同期不変部分空間で計算した。今回は群内分裂を許す全200次元試験を追加していない。</p>
<h2>2. 二分探索と精度確認</h2>
<p>両端で行き先が静止／振動に分かれることを確認後、中点を積分し、その行き先と同じ側の端点を置き換える。16回繰り返す。未解決の場合は区間を更新せず停止する実装である。途中の軌道を境界へ投影したり、周期軌道へ戻したりはしていない。</p>
<p>DOP853、相対許容誤差2e-12と2e-10、絶対許容誤差はその1/100、最大ステップ0.15。時間3000で前回と同じ判定条件を確認し、未解決なら6000まで延長する。各精度18初期条件（両端＋16中点）を計算した。断面は \(x_1=0,\dot x_1>0\) のイベント検出を使い、保存用の等間隔サンプリングによる交差推定は使わない。</p>
<p>静止条件：全6状態の既知同期固定点からの最大差1e-8未満、速度1e-10未満。振動条件：最後の200時間内に断面交差6点以上があり、直近6点の既知親周期解からの最大差と直近5組の連続交差差がともに1e-7未満。有限時間での数値収束判定である。</p>
<p>最終区間（高精度）：FINEBRACKET。幅 WIDTH。低精度：COARSEBRACKET。両区間は重なった。これはこの初期状態直線の座標 \(a\) の区間であって、結合強度Kの分岐点区間ではない。単一の境界交差であることや最終区間内の全点の分類までは保証しない。</p>
<p>追加確認：最終区間の両端を相対誤差2e-13・最大ステップ0.075で再積分し、時間3000と6000の両方で下端は静止、上端は振動だった。計38初期条件・精度の組合せを確認した。</p>
<p>精度依存も残す：同じ最終上端の離脱時刻は、相対誤差2e-10では774.25、2e-12では698.72875、2e-13かつ半分の最大ステップでは698.72869だった。従って低精度の滞在時間は定量的に収束していない。一方、高精度2設定では離脱時刻と最小距離（6.677e-10と6.713e-10）が近い。行き先や区間の一致だけで過渡時間の精度まで保証しない。</p>
<h2>3. 不安定周期解への距離</h2>
\[
d_j=\min_{\ell=1,2}\|z(t_j)-s_\ell\|_\infty .
\]
<p>\(t_j\) は上向き断面交差時刻、\(s_1,s_2\) は不安定周期2倍軌道が1周期に通る二つの断面点。二つの点のうち近い方との全6状態差を用いるので、等時間比較の位相ずれを周期軌道からの離脱と取り違えない。第2断面点は相対誤差2e-13・最大ステップ0.03で独立に再積分して求めた。</p>
<p>表の最小距離と離脱時刻は最初の不安定周期（約37.76）を過ぎた交差点から計算する。離脱時刻は初めて断面距離が0.001を超える時刻と定義した記述量であり、行き先の判定条件ではない。探索中に最も小さい距離を得た点は BESTLABEL。これは観測後に選んだ代表例であり、以下に全高精度試行を残す。</p>
<figure><img src="../analysis/three_basin_bisection/section_approach.png" alt="二分探索による不安定周期解への接近"><figcaption>初期端点、途中の中点、および最小距離を得た試行の断面距離。点だけを表示し、静止後の断面消失部分を結ばない。図は初期1500時間を表示し、行き先判定には3000（必要時6000）まで積分した。</figcaption></figure>
<table><tr><th>試行</th><th>初期座標a</th><th>行き先</th><th>最小断面距離</th><th>離脱時刻</th></tr>TABLE</table>
<h2>4. 長い過渡との関係</h2>
<p>線形近似では不安定方向の振幅は \(c(t)\simeq c(0)e^{\lambda_u t}\) と増幅する。ここで</p>
\[
\lambda_u=\frac{\log|\mu_u|}{T_{\rm s}}\simeq RATE,\qquad
t_{\rm escape}\simeq\frac{1}{\lambda_u}\log\frac{c_{\rm exit}}{|c(0)|}.
\]
<p>\(\mu_u\) は不安定Floquet乗数、\(T_{\rm s}\) はその周期、\(c_{\rm exit}\) は線形近傍を離れる振幅の目安。この近似なら初期不安定成分を半分にすると滞在時間は約 HALFTIME 延びる。ただし二分探索の中点が真の境界へ単調に近づくとは限らず、直線座標の幅をそのまま不安定成分と同一視して回帰してはいない。</p>
<p>今回の結果は、安定方向に近づき、不安定方向にゆっくり離れるサドル型周期軌道の近傍通過が、長い過渡を生むという解釈を支持する。既存の大きな見かけの群数を持つ過渡すべてがこの同じ機構であるとは言えない。</p>
<p>探索的な照合：高精度の最終上端について、最接近後かつ断面距離1e-7〜1e-3の区間で対数距離の傾きを求めると、二つの交差系列で0.02268997と0.02268456となり、Floquet指数0.02271561との差は約0.14%以内だった。二つの断面点は振幅の係数が違い得るため、交差の偶数番目・奇数番目を別々に当てはめた。これは図を見た後の探索的フィットであり、独立の仮説検定ではない。距離窓を変えた結果も集計JSONに保存した。</p>
<h2>5. 限界と再現</h2>
<p>全境界、フラクタル性、他の位相・人口比・K、吸引域体積は未調査。二分区間は浮動小数点計算と二精度照合による数値的区間で、区間演算による厳密保証ではない。今回は以前の全100素子両側試験に代わる全空間検証ではない。原稿の中心的解釈は変更していない。</p>
<pre>python scripts/three_basin_bisection.py --rtol 2e-12
python scripts/three_basin_bisection.py --rtol 2e-10
python scripts/three_basin_bisection.py --rtol 2e-13 --max-step 0.075 --check-only
python scripts/report_three_bisection.py
node scripts/check_report_mathjax.cjs reports/three_basin_bisection.html</pre>
<p>入力：analysis/three_doubled_branch/confirmed_sign1_tol2e-12/point04.npz と point04_parameters.npz。出力：analysis/three_basin_bisection/tol*/ 内の初期状態・固有方向・全断面点・終状態・各試行判定・各段階の区間。同名の再実行は派生出力を再生成する。</p>
<p><a href="../analysis/three_basin_bisection/summary.json">集計とソースハッシュ</a> ／ <a href="../scripts/three_basin_bisection.py">計算コード</a> ／ <a href="../scripts/report_three_bisection.py">レポート生成コード</a></p>
<p>HTMLのMathJax設定と区切りを自動検査。ブラウザの実描画検査は未実施。MathJax読込にはネット接続が必要。</p></body></html>'''
replace=dict(BESTDIST=f'{best["min_section_distance"]:.3e}',
    BESTLABEL=best['label'],FINEBRACKET=f'[{brackets[-1]["lo"]:.12g}, {brackets[-1]["hi"]:.12g}]',
    COARSEBRACKET=f'[{cb[-1]["lo"]:.12g}, {cb[-1]["hi"]:.12g}]',
    WIDTH=f'{brackets[-1]["width"]:.6e}',RATE=f'{rate:.8f}',
    HALFTIME=f'{np.log(2)/rate:.2f}',TABLE=table)
for key,value in replace.items():html=html.replace(key,value)
(ROOT/'reports/three_basin_bisection.html').write_text(html,encoding='utf-8')
print(json.dumps(stats,indent=2))

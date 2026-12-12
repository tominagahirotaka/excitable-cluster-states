"""Section-distance scaling near C's subcritical flip; not a basin-volume test."""
import json,hashlib
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from three_cluster_stability import ROOT,ThreeOrbit

base=ROOT/'analysis/three_doubled_branch'
out=ROOT/'analysis/three_flip_scaling';out.mkdir(parents=True,exist_ok=True)
model=ThreeOrbit('C',2e-13)
critical=json.loads((base/'nearflip_sign1_tol2e-13/critical.json').read_text())
kc=critical['K'];rows=[]
sources=[('nearflip_sign1_tol2e-13',range(4)),
         ('confirmed_sign1_tol2e-12',range(2,6)),
         ('nearflip_sign1_tol2e-12',range(4))]
def event(t,z):return z[0]
event.direction=1
for folder,indices in sources:
    data=json.loads((base/folder/'results.json').read_text())
    for j in indices:
        r=data[j];assert r['valid'] and r['primitive_doubled'] and not r['stable']
        d=np.load(base/folder/f'point{j:02d}.npz')
        par=np.load(base/folder/f'point{j:02d}_parameters.npz')
        k=float(d['K']);w=d['w'];wp=par['parent']
        sol=solve_ivp(lambda t,z:model.rhs(z,k),(0,w[-1]*1.05),w[:6],
            method='DOP853',rtol=2e-13,atol=2e-15,max_step=.03,events=event)
        assert sol.success
        ii=np.where((sol.t_events[0]>.1*w[-1])&(sol.t_events[0]<.9*w[-1]))[0]
        assert len(ii)==1
        s=np.array([w[:6],sol.y_events[0][ii[0]]])
        dd=np.linalg.norm(s-wp[:6],axis=1)
        tag=f'{folder}_point{j:02d}'
        pr=model.audit(wp,k,out/f'{tag}_parent.npz')
        assert pr['valid'] and pr['stable']
        pe=np.array([complex(*v) for v in pr['collective_eigenvalues']])
        mu_p=float(pe[np.argmin(abs(pe+1))].real)
        mu_s=r['collective_max']
        row=dict(source=folder,index=j,a=r['amplitude_coordinate'],K=k,deltaK=kc-k,
            distance1=float(dd[0]),distance2=float(dd[1]),mean_distance=float(dd.mean()),
            parent_multiplier=mu_p,saddle_multiplier=mu_s,
            multiplier_ratio=(mu_s-1)/(4*(1+mu_p)),
            saddle_exponent=float(np.log(mu_s)/w[-1]),
            parent_decay_rate=float(-np.log(abs(mu_p))/wp[-1]),
            parent_valid=pr['valid'],parent_max=pr['max_all'],
            saddle_return=r['return_error'],saddle_neutral_error=r['neutral_error'])
        rows.append(row)
        np.savez_compressed(out/f'{tag}_sections.npz',saddle_sections=s,
                            parent_section=wp[:6],K=k)
        print(json.dumps(row),flush=True)
(out/'points.json').write_text(json.dumps(rows,indent=2))
canonical=rows[:8];near=rows[:4];compare=rows[8:]
exponents={}
for n in (3,4,5):
    rr=canonical[:n]
    exponents[str(n)]=float(np.polyfit(np.log([r['deltaK'] for r in rr]),
                                      np.log([r['mean_distance'] for r in rr]),1)[0])
check=dict(max_K_difference=max(abs(a['K']-b['K']) for a,b in zip(near,compare)),
    max_distance_difference=max(abs(a['mean_distance']-b['mean_distance']) for a,b in zip(near,compare)))
sources_code=['scripts/shoot_three_doubled_branch.py','scripts/three_flip_scaling.py','scripts/three_cluster_stability.py']
summary=dict(K_PD=kc,near_fit_exponent=exponents['4'],fit_window_checks=exponents,
    precision=check,near_D_over_sqrt_delta=[r['mean_distance']/np.sqrt(r['deltaK']) for r in near],
    near_exponent_over_delta=[r['saddle_exponent']/r['deltaK'] for r in near],
    tight_audit_rtol_requested=2e-14,tight_audit_rtol_effective=float(100*np.finfo(float).eps),
    sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources_code})
(out/'summary.json').write_text(json.dumps(summary,indent=2))
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
x=np.array([r['deltaK'] for r in canonical]);y=np.array([r['mean_distance'] for r in canonical])
axes[0].loglog(x,y,'o',label='Mean of two section distances')
axes[0].loglog(x,(y[0]/np.sqrt(x[0]))*np.sqrt(x),'--',label='Square-root reference')
axes[0].set(xlabel='K_PD - K',ylabel='Section distance (Euclidean norm)')
axes[1].semilogx(x,[r['multiplier_ratio'] for r in canonical],'o')
axes[1].axhline(1,color='gray',ls='--')
axes[1].set(xlabel='K_PD - K',ylabel='(mu_s - 1) / [4 (1 + mu_p)]')
axes[0].legend(fontsize=8)
for ax in axes:ax.grid(alpha=.2)
fig.tight_layout()
for ext in ('png','svg','pdf'):fig.savefig(out/f'local_scaling.{ext}',dpi=180)
plt.close(fig)
table=''.join(f'<tr><td>{r["K"]:.12f}</td><td>{r["deltaK"]:.3e}</td><td>{r["mean_distance"]:.7f}</td><td>{r["parent_multiplier"]:.8f}</td><td>{r["saddle_multiplier"]:.8f}</td><td>{r["multiplier_ratio"]:.5f}</td></tr>' for r in canonical)
html=r'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>検証5：分岐点近傍の周期軌道間距離</title>
<script>window.MathJax={tex:{inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']]}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>body{max-width:1100px;margin:32px auto;padding:0 22px;font-family:system-ui,sans-serif;line-height:1.85;color:#203040}table{border-collapse:collapse;width:100%;font-size:.85rem}td,th{border:1px solid #ccd4da;padding:7px;text-align:right}th{background:#edf2f6}img{width:100%}.note{padding:16px;background:#eef5fa;border-left:4px solid #35769b}pre{white-space:pre-wrap;background:#f3f5f7;padding:16px}</style></head><body>
<h1>検証5：安定振動と不安定周期解の接近則</h1><p>2026-09-15 ／ 人口34:33:33の枝Cに限定</p>
<p class="note">周期倍分岐点に近づくと、安定な3群周期解と不安定な周期2倍解の断面距離は、分岐点までのKの距離の平方根に近い割合で縮小した。最近傍4点の指数は FIT。Floquet乗数の関係も、亜臨界周期倍分岐の局所正規形から予測される比へ近づいた。ただし、この軌道間距離を吸引域の幅や体積そのものとは呼ばない。</p>
<h2>1. 対象と距離の定義</h2>
<p>モデルは<a href="three_doubled_basin_sides.html">検証3の定義</a>と同じ。\(N=100\)、人口34:33:33、\((\epsilon,\beta,\gamma)=(0.3,0.7,0.5)\)。分岐点は \(K_{\rm PD}\simeq-0.181235358589\)。これは同期固定点の局所安定性境界 \(K_1\) とは異なる。</p>
\[
\Delta=K_{\rm PD}-K>0,\qquad
D=\frac{\|s_1-p\|_2+\|s_2-p\|_2}{2}.
\]
<p>\(p\) は安定な元周期解の上向き断面点、\(s_1,s_2\) は不安定周期2倍解の二つの上向き断面点。断面は \(x_1=0,\dot x_1>0\)（第1群代表）で、全6代表状態のEuclid距離を取る。異なる時刻の波形を同時刻で引き算する方法ではない。二つの個別距離も保存した。これは断面と座標に依存する幾何学的距離で、全軌道間の最短距離や全200次元の人口重み付き距離ではない。</p>
<h2>2. 追加計算と監査</h2>
<p>既存の補助振幅座標0.016、0.032、0.064、0.1に加え、分岐点に近い0.001、0.002、0.004、0.008を再計算。追加4点は相対許容誤差2e-12と2e-13の二精度で射撃した。非零半周期差を指定する拡張射撃法は<a href="three_doubled_branch.html">検証2</a>と同じで、未知量は6状態・周期・K。モデルや受理条件は変更していない。</p>
<p>射撃DOP853の最大ステップ0.04、絶対許容誤差は相対値の1/100。独立監査は相対誤差を射撃の1/10、絶対誤差を射撃相対値の1/1000、最大ステップ0.03とし、状態・集団変分・群内変分を積分。帰還誤差1e-7未満、中立誤差・接ベクトル誤差1e-6未満、代表間周期最大距離の最小値1e-4超、指定交差数2などを要求した。元周期解も各Kで全系Floquet監査し、すべて安定と確認した。</p>
<p>距離測定の第2断面点はDOP853、相対誤差2e-13、絶対誤差2e-15、最大ステップ0.03でイベント検出。周期軌道を扱うため過渡除去や乱数初期条件は使わない。保存初期周期状態・補助座標を入力として再現する。追加4点の二精度差は、Kで最大 KERR、距離Dで最大 DERR。</p>
<p>実装上の精度下限：高精度監査で指定した相対誤差2e-14は、SciPyが倍精度浮動小数点の下限2.220446049250313e-14へ引き上げた。実効値はこの下限であり、指定値どおりに2e-14が使われたとは記述しない。警告は確認済みで、より高い任意精度計算を実施したわけではない。</p>
<h2>3. 結果</h2>
<figure><img src="../analysis/three_flip_scaling/local_scaling.png" alt="断面距離の平方根則と乗数比"><figcaption>左：断面距離Dと平方根則の参照線。参照線は最近傍点で規格化したもので、独立な解析的係数ではない。右：正規形で分岐点へ近づくと1に収束する乗数比。測定点間に未確認の枝を描いていない。</figcaption></figure>
<table><tr><th>K</th><th>Δ</th><th>D</th><th>元周期乗数μp</th><th>不安定乗数μs</th><th>乗数比</th></tr>TABLE</table>
<p>最近傍4点で \(\log D\) を \(\log\Delta\) に対して線形近似した指数は FIT。窓を最近傍3点・5点へ変えた指数は FIT3、FIT5。これは決定論的データの数値的スケーリング検査であり、統計的な信頼区間ではない。平方根則を仮定して補助振幅を距離に置き換えたのではなく、各周期軌道から断面点を直接測った。</p>
<h2>4. 局所理論との対応</h2>
<p>滑らかで非退化な周期倍分岐に対する局所説明として、中心多様体上の断面写像を次の形で考える。これは本モデルの正規形係数を解析的に算出したという意味ではない。</p>
\[
u_{n+1}=-(1-\eta)u_n-bu_n^3+\text{高次項},
\qquad \eta>0,\quad b>0 .
\]
<p>\(u\) は臨界方向の局所座標、\(n\) は断面通過回数、\(\eta=1+\mu_p\) は安定側の小さい量、\(b\) はこの座標での正の三次係数。三次打切りでは元周期軌道に対応する \(u=0\) は安定で、不安定な2周期点 \(\pm r\) は</p>
\[
r^2=\eta/b,\qquad
\mu_s=(1+2\eta)^2=1+4\eta+O(\eta^2).
\]
<p>従って非退化な \(\eta\propto\Delta\) と滑らかな座標変換の下では \(D\propto\sqrt{\Delta}\) および \((\mu_s-1)/[4(1+\mu_p)]\to1\) が期待される。データはこの二つの関係と整合する。有限振幅での係数・高次補正や遠方枝には、この打切り式をそのまま適用しない。</p>
<p>また不安定周期解の指数 \(\lambda_u=\log|\mu_s|/T_s\) は局所的にΔに比例して小さくなると予想される。したがって分岐点に近い不安定周期解からの離脱は遅くなり得る。ただし実際の滞在時間には初期状態の境界からのずれも効く。今回新しいKで長時間の吸引域二分探索をしたわけではない。</p>
<h2>5. 吸引域について言える範囲</h2>
<p><a href="three_basin_bisection.html">前回の境界二分探索</a>はK=-0.183920073762の1点で実施した。今回の全Kで、この不安定枝の安定多様体が同じ二つの吸引域を隔てることを直接確認したわけではない。</p>
<p>従って「安定振動と境界候補の不安定軌道が接近する」は支持されるが、「吸引域全体の幅が平方根で縮む」「振動の出現確率が平方根で減少する」は未検証である。確認には複数Kでの方向別境界探索・全素子摂動が必要。今回の局所幾何だけから3・5・7クラスターの全安定領域の包含関係は導けない。原稿本文の中心的主張は変更していない。</p>
<h2>6. 再現資料</h2>
<pre>python scripts/shoot_three_doubled_branch.py --label nearflip --rtol 2e-12 --magnitudes 0.001 0.002 0.004 0.008
python scripts/shoot_three_doubled_branch.py --label nearflip --rtol 2e-13 --magnitudes 0.001 0.002 0.004 0.008
python scripts/three_flip_scaling.py
node scripts/check_report_mathjax.cjs reports/three_flip_scaling.html</pre>
<p><a href="../analysis/three_flip_scaling/points.json">全測定点・出典</a> ／ <a href="../analysis/three_flip_scaling/summary.json">精度差・フィット窓・ソースハッシュ</a> ／ <a href="../scripts/three_flip_scaling.py">解析・HTML生成コード</a></p>
<p>既存の周期枝データは削除・上書きせず、nearflip名の追加データと専用解析ディレクトリを使用。同名コマンドの再実行はその派生出力を再生成する。MathJax設定・区切りは自動検査、実ブラウザ描画は未検査。数式読込にはネット接続が必要。</p>
</body></html>'''
rep=dict(TABLE=table,FIT=f'{exponents["4"]:.6f}',FIT3=f'{exponents["3"]:.6f}',
         FIT5=f'{exponents["5"]:.6f}',KERR=f'{check["max_K_difference"]:.3e}',
         DERR=f'{check["max_distance_difference"]:.3e}')
for key in sorted(rep,key=len,reverse=True):html=html.replace(key,rep[key])
(ROOT/'reports/three_flip_scaling.html').write_text(html,encoding='utf-8')
print(json.dumps(summary,indent=2))

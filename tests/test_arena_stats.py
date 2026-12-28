"""Verify the static Space's browser calculations against SciPy and rank ANOVA."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

NODE = shutil.which("node")
SCRIPT = Path(__file__).resolve().parents[1] / "creditarena" / "stats.js"
pytestmark = pytest.mark.skipif(
    NODE is None, reason="Node.js is required to exercise the browser module"
)


def _compare(panels):
    # Load as an ES module even on Node versions which treat .js as CommonJS.
    runner = """
        import {readFileSync} from "node:fs";
        const source = readFileSync(process.argv[1], "base64");
        const {compare} = await import("data:text/javascript;base64," + source);
        const results = JSON.parse(readFileSync(0, "utf8")).map(panel => {
            try {
                const result = compare(panel);
                if (result.statistic === Infinity) result.statistic = "Infinity";
                return result;
            } catch (error) {
                if (error instanceof RangeError) return error.message;
                throw error;
            }
        });
        console.log(JSON.stringify(results));
    """
    completed = subprocess.run(
        [NODE, "--input-type=module", "-e", runner, str(SCRIPT)],
        input=json.dumps(panels, allow_nan=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    return json.loads(completed.stdout)


def test_release_picker_orders_and_validates_both_tasks():
    script = """
        import {readFileSync} from "node:fs";
        import assert from "node:assert/strict";
        const mod = await import("data:text/javascript;base64," + readFileSync(process.argv[1],"base64"));
        const pins = {v1:'1'.repeat(40),v10:'2'.repeat(40),'v2.1':'3'.repeat(40)};
        const notes = Object.fromEntries(Object.keys(pins).map(tag=>[tag,{title:tag,summary:'Example'}]));
        const release = {version:'v10',revision:pins.v10,versions:pins,notes,
                         format:'parquet',dataset:mod.dataset,profiles:['v1']};
        assert.deepEqual(mod.releaseOrder(release),['v10','v2.1','v1']);
        for (const diff of [{revision:pins.v1},{dataset:'other'},{notes:{}},{profiles:['v9']},
                            {versions:{...pins,'../v2':pins.v1}}])
            assert.throws(()=>mod.releaseOrder({...release,...diff}));
        for (const primary of ['AUC','R2']) {
            const panel = {keys:[primary,'CalibrationBias'],datasets:{a:'Example'},
                           methods:{b:{name:'Baseline',family:'TFM'}},
                           folds:{a:{b:Array.from({length:5},()=>[.5,0])}}};
            const check=()=>mod.checkPanel(panel,primary,['TFM']);
            check();
            panel.methods.b.name='<invalid>';
            assert.throws(check);
            panel.methods.b.name='Baseline';
            panel.folds.a.b.pop();
            assert.throws(check);
        }
        const panels = {pd:{datasets:{a:'First',b:'Second'}},lgd:{datasets:{c:'Third'}}};
        const example = paper=>({paper,rows:100,numeric:3,categorical:1,rate:24,missing:2});
        const profiles = {pd:{a:example('PD1'),b:example('PD2')},lgd:{c:example('LGD1')}};
        const validate=()=>mod.checkProfiles(profiles,panels);
        validate();
        profiles.pd.b.paper='PD1';
        assert.throws(validate);
        profiles.pd.b.paper='LGD1';
        assert.throws(validate);
        delete profiles.pd.b;
        assert.throws(validate);
    """
    subprocess.run(
        [NODE, "--input-type=module", "-e", script, str(SCRIPT.with_name("releases.js"))],
        check=True,
        timeout=30,
    )


def test_arena_matches_scipy_with_ties_and_tiny_p_values():
    rng = np.random.default_rng(42)
    panels = []
    for n, k in [(2, 2), (3, 5), (7, 40), (14, 46), (14, 4), (7, 4), (19, 100)]:
        noise = rng.normal(size=(n, k))
        panels.extend([noise, np.round(noise), noise + np.linspace(-2, 2, k)])
    results = _compare([panel.tolist() for panel in panels])
    for panel, result in zip(panels, results, strict=True):
        n, k = panel.shape
        ranks = stats.rankdata(-panel, axis=1)
        means = ranks.mean(axis=0)
        assert result["ranks"] == pytest.approx(means)
        assert (result["df1"], result["df2"]) == (k - 1, (k - 1) * (n - 1))
        if k >= 3:
            assert result["friedman"] == pytest.approx(stats.friedmanchisquare(*panel.T).statistic)
        between = n * np.square(means - ranks.mean()).sum()
        residual = np.square(ranks - means).sum()
        f = (n - 1) * between / residual if residual else (np.inf if between else 0)
        assert float(result["statistic"]) == pytest.approx(f, rel=1e-12)
        p = stats.f.sf(f, k - 1, (k - 1) * (n - 1))
        assert result["p"] == pytest.approx(p, rel=1e-10, abs=1e-300)


def test_arena_nemenyi_table():
    methods = np.arange(2, 101)
    results = _compare([[list(range(k)), [1] * k] for k in methods])
    q = stats.studentized_range.ppf(0.95, methods, np.inf) / np.sqrt(2)
    expected = q * np.sqrt(methods * (methods + 1) / 12)
    assert [r["cd"] for r in results] == pytest.approx(expected, rel=1e-12)


def test_arena_boundaries():
    tied, ordered, balanced = _compare(
        [
            [[1, 1, 1], [2, 2, 2]],
            [[1, 3, 3], [0, 4, 4]],
            [[1, 2], [2, 1]],
        ]
    )
    assert tied["ranks"] == [2, 2, 2]
    assert (tied["friedman"], tied["statistic"], tied["p"]) == (0, 0, 1)
    assert ordered["ranks"] == [3, 1.5, 1.5]
    assert (ordered["friedman"], ordered["statistic"], ordered["p"]) == (4, "Infinity", 0)
    assert (balanced["statistic"], balanced["p"]) == (0, 1)


def test_arena_rejects_incomplete_panels():
    results = _compare(
        [
            [],
            [[1, 2]],
            [[1], [2]],
            [[1, 2], [3]],
            [[1, 2], [3, None]],
            [[1, "2"], [3, 4]],
            [[1] * 101, [1] * 101],
        ]
    )
    assert all(isinstance(error, str) for error in results)


def test_public_rank_normalization_coverage_and_frontier():
    source = SCRIPT.with_name("analysis.js")
    script = """
        import {readFileSync} from "node:fs";
        import assert from "node:assert/strict";
        const mod = await import("data:text/javascript;base64," + readFileSync(process.argv[1],"base64"));
        const make = xs=>xs.map(x=>[x, x===0?null:x]);
        const data = {keys:['R2','fit_time'], methods:{a:{name:'A'},b:{name:'B'},c:{name:'C'}},
         folds:{one:{a:make([0,2,2,2,4]),b:make([2,2,2,2,2]),c:make([1,1,1,1,1])},
         two:{a:make([6,6,6,6,6]),b:make([3,3,3,3,3]),c:make([3,3,3,3,3])}}};
        const analyze=(agg, norm=false)=>mod.analyze(data,['one','two'],'R2',agg,norm);
        const rows=analyze('mean');
        assert.equal(rows[0].value,4);
        assert.equal(rows[0].wins,.75);
        assert.equal(rows[1].wins,.25);
        // A perfect score stored one float below 1 shares the win; a lower one does not.
        const near = {keys:['AUC'], methods:{a:{name:'A'},b:{name:'B'},c:{name:'C'}},
         folds:{one:{a:Array(5).fill([1]),b:Array(5).fill([1-2**-53]),c:Array(5).fill([1-2**-52])}}};
        assert.deepEqual(mod.analyze(near,['one'],'AUC','mean',false).map(r=>r.wins),[.5,.5,0]);
        assert.deepEqual(analyze('meanRank').map(r=>r.value),[1.25,2,2.75]);
        assert.deepEqual(analyze('median',true).map(r=>r.value),[1,.5,0]);
        assert.equal(mod.times(data,['one','two'],'a','fit_time','median'),null);
        assert.deepEqual(mod.analyze(data,['one','two'],'fit_time','mean',false).map(r=>r.id),['c','b']);
        assert.deepEqual(mod.frontier([{cost:1,score:2},{cost:3,score:1},{cost:4,score:3}]),
                         [{cost:1,score:2},{cost:4,score:3}]);
        assert.ok(mod.quality('CalibrationBias',-.01)>mod.quality('CalibrationBias',.03));
    """
    subprocess.run([NODE, "--input-type=module", "-e", script, str(source)], check=True)


def test_frontier_navigation_and_notebook_zoom():
    """Exercise the actual chart math without a browser or private results."""
    import pandas as pd

    from src.visualizations.experiment_plots import _frontier_zoom_box

    frame = pd.DataFrame({
        "time": [0.01, 1, 2, 2.4, 3, 5, 6, 8, 10, 400, 900],
        "y": [0.31, 0.261, 0.242, 0.239, 0.229, 0.24, 0.23, 0.228, 0.25, 0.34, 0.30],
    })
    points = [{"x": np.log10(t), "y": y} for t, y in frame.to_numpy()]
    x0, x1, y0, y1, _ = _frontier_zoom_box(frame, True, maximize=False)
    runner = """
        import {readFileSync} from "node:fs";
        import assert from "node:assert/strict";
        const source = file => readFileSync(process.argv[1] + '/' + file, 'utf8');
        const url = text => 'data:text/javascript;base64,' + Buffer.from(text).toString('base64');
        const analysis = url(source('analysis.js'));
        const chart = url(source('frontier.js').replace('./analysis.js', analysis));
        const {viewport, magnify, detailBounds, ordinate, timeScale} = await import(chart);
        const scale = timeScale([0, .01, .1, 1, 10], true);
        assert.ok(0 < scale.position(0) && scale.position(0) < scale.split);
        assert.ok(scale.split < scale.position(.01));
        const spacing = scale.position(.1) - scale.position(.01);
        assert.ok(Math.abs(scale.position(10) - scale.position(1) - spacing) < 1e-12);
        for (const t of [.01, .1, 1, 10]) {
          assert.ok(Math.abs(scale.value(scale.position(t)) - Math.log10(t)) < 1e-12);
        }
        // Panning entirely into the zero band must leave no positive tick range.
        assert.equal(scale.value(0),scale.value(scale.split));
        assert.equal(timeScale([0, 0],true),null);
        assert.equal(timeScale([1, 2],true).split,0);
        const linear = timeScale([0, 1, 2], false);
        assert.equal(linear.position(0),0);
        assert.equal(linear.position(2),2 * linear.position(1));
        assert.ok(timeScale([0, .001],true).position(.001) > scale.split);
        const {times} = await import(analysis);
        const anchor = {x:.15,y:.8};
        const zoom = magnify(viewport(),4,anchor);
        for(const [coord,span] of [['x','w'],['y','h']]){
          assert.ok(Math.abs(zoom[coord]+anchor[coord]*zoom[span]-anchor[coord])<1e-12);
        }
        assert.deepEqual(magnify(zoom, .25, anchor),viewport());
        const pan = magnify(zoom,1,anchor,{x:-100,y:100});
        assert.deepEqual(pan,{w:.25,h:.25,x:.75,y:0});
        assert.deepEqual(viewport(-2,3,-4,2),{w:1/64,h:1,x:63/64,y:0});
        assert.equal(ordinate('AUC',false,false,.75),.25);
        assert.equal(ordinate('R2',false,false,-.25),1.25);
        assert.equal(ordinate('RMSE',false,false,.25),.25);
        assert.equal(ordinate('RMSE',false,true,.25),.75);
        assert.equal(ordinate('CalibrationBias',false,false,-.02),.02);
        assert.equal(ordinate('Optimal_Profit',false,false,10),-10);
        assert.equal(ordinate('AUC',true,false,4),4);
        const data = {keys:['total_time'],folds:[1,3,200].map(t=>({a:Array(5).fill([t])}))};
        assert.equal(times(data,[0,1,2],'a','total_time','median'),3);
        assert.equal(times(data,[0,1,2],'a','total_time','mean'),68);
        // Uneven folds of 12 rows have sizes 3, 3, 2, 2, 2.
        const sizes = {0:{rows:12},1:{rows:5000},2:{rows:10000}};
        const uneven = {keys:['total_time'],folds:[
            {a:[3,3,2,2,2].map(n=>[n])}, ...data.folds.slice(1)]};
        assert.equal(times(uneven,[0],'a','total_time','mean',sizes),1000);
        assert.equal(times(uneven,[0,1,2],'a','total_time','median',sizes),100);
        assert.equal(times(uneven,[0,1,2],'a','total_time','mean',sizes),1103/3);
        assert.equal(times(uneven,[0],'a','total_time','mean',{}),null);
        const zero = {keys:['hpo_time'],folds:[{a:Array(5).fill([0])}]};
        assert.equal(times(zero,[0],'a','hpo_time','mean',sizes),0);
        zero.folds[0].a[3] = [null];
        assert.equal(times(zero,[0],'a','hpo_time','mean',sizes),null);
        assert.equal(detailBounds([]),undefined);
        console.log(JSON.stringify(detailBounds(JSON.parse(readFileSync(0,'utf8')))));
    """
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", runner, str(SCRIPT.parent)],
        input=json.dumps(points),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == pytest.approx([np.log10(x0), np.log10(x1), y0, y1])


def test_win_matrix_uses_dataset_means_and_keeps_ties_in_denominator():
    source = SCRIPT.with_name("analysis.js")
    script = """
        import {readFileSync} from "node:fs";
        import assert from "node:assert/strict";
        const mod = await import("data:text/javascript;base64," + readFileSync(process.argv[1],"base64"));
        const panel = {keys:['AUC','RMSE','CalibrationBias'],methods:{a:{name:'A'},b:{name:'B'}},folds:{}};
        for(const [key, a, b] of [['one',[.9,.9,.9,.9,.1],.8], ['two',[.6,.6,.6,.6,.6],.5],
                                  ['three',[.5,.5,.5,.5,.5],.5]]){
            panel.folds[key]={a:a.map(x=>[x,x,x]), b:Array(5).fill([b,b,-b])};
        }
        for(const metric of panel.keys){
            const rows=mod.analyze(panel,Object.keys(panel.folds),metric,'mean',false);
            const match=mod.matchup(rows.find(r=>r.id==='a'),rows.find(r=>r.id==='b'));
            assert.equal(match.wins,1);
            assert.equal(match.losses,1);
            assert.equal(match.ties,1);
            assert.equal(match.rate,1/3);
            assert.equal(match.diff[0]>0, metric!=='AUC');
        }
    """
    subprocess.run([NODE, "--input-type=module", "-e", script, str(source)], check=True)


def test_model_selection_uses_available_generations_before_metric_eligibility():
    source = SCRIPT.with_name("analysis.js")
    script = """
        import {readFileSync} from "node:fs";
        import assert from "node:assert/strict";
        const {selectMethods, analyze, generations} = await import(
            "data:text/javascript;base64," + readFileSync(process.argv[1],"base64"));
        const tfm = ['TFM'], both = [...tfm,'Gradient boosting'];
        const versions = Object.values(generations).flat(2);
        assert.equal(new Set(versions).size, versions.length);
        const methods = Object.fromEntries([...versions,'standalone'].map(id=>[id,{name:id,family:'TFM'}]));
        methods.catboost={name:'CatBoost',family:'Gradient boosting'};
        const current = selectMethods(methods,both,true);
        assert.deepEqual(Object.keys(current).sort(),[
            'causilo','tabpfn-3.5','tabpfn-3.5-fast','mitra-v2','tabicl-v2',
            'kumo-tabular','kumo-tabular-medium','kumo-tabular-small','standalone','catboost'
        ].sort());
        assert.deepEqual(selectMethods(methods,both,false),methods);
        const historical = Object.fromEntries(['tabpfn-real','tabpfn','catboost','tabpfn-v2']
            .map(id=>[id,methods[id]]));
        assert.deepEqual(Object.keys(selectMethods(historical,tfm,true)), ['tabpfn-real','tabpfn-v2']);
        const panel = {keys:['AUC','total_time'],methods:selectMethods(historical,both,true),
            folds:{d:{tabpfn:Array(5).fill([1,1]), 'tabpfn-v2':Array(5).fill([.75,null]),
                      'tabpfn-real':Array(5).fill([.5,null]),catboost:Array(5).fill([.25,2])}}};
        const results=analyze(panel,['d'],'AUC','mean',true);
        assert.deepEqual(results.map(r=>[r.value,r.avgRank,r.wins]),[[1,1,1],[.5,2,0],[0,3,0]]);
        assert.deepEqual(analyze(panel,['d'],'total_time','mean',false).map(r=>r.id),['catboost']);
    """
    subprocess.run([NODE, "--input-type=module", "-e", script, str(source)], check=True)

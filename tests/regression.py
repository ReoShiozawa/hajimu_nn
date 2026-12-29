"""一時作業ディレクトリで実際のはじむ本体を使う。"""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
exe = Path(sys.argv[1]).resolve()
plugin = (root / ("hajimu_nn" + ".hjp")).as_posix()

def run(source):
    path = work / "test.jp"
    path.write_text(f'取り込む "{plugin}" として P\n' + source, encoding="utf8")
    result = subprocess.run([exe, path], cwd=work, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return result.stdout.strip().splitlines()

def reject(calls):
    checks = []
    for call in calls:
        checks.append(f'print(is_null(P{call}))')
        checks.append('print(P["last_error"]() != "")')
    results = run("\n".join(checks))
    assert results == ["真"] * len(checks), list(zip(checks, results))

with tempfile.TemporaryDirectory() as temp:
    work = Path(temp)
    result = run("""
var inputs = [[0,0],[0,1],[1,0],[1,1]]
var labels = [3,9,9,3]
var opts = [["hidden",[8]],["activation","tanh"],["epochs",300],["learning_rate",0.03],["seed",7]]
var model = P["分類学習"](matrix(inputs),vector(labels),opts)
print(P["予測"](model,inputs)==labels)
print(P["classes"](model)==[3,9])
print(P["評価"](model,inputs,labels)[1]==1)
var probs = P["predict_proba"](model,inputs)
print(abs(probs[0][0]+probs[0][1]-1)<0.000001)
print(P["学習履歴"](model)[299][1]<P["history"](model)[0][1])
print(P["save"](model,"分類.hnn"))
var another = P["fit_classifier"](inputs,labels,opts)
print(P["確率予測"](another,inputs)==probs)
print(is_null(P["predict"](model,[[1]])))
print(P["release"](model))
print(is_null(P["解放"](model)))
var features=astype(matrix([[1],[2],[3],[4],[5],[6]]),"f32")
var targets=vector([3,5,7,9,11,13])
var reg=P["検証付回帰学習"](features,targets,[["隠れ層",[]],["学習率",0.05],["反復数",500],["打切り",60]],[[7],[8]],[15,17])
print(P["評価"](reg,[[9],[10]],[19,21])[2]>0.99)
print(P["最良反復"](reg)<=len(P["history"](reg)))
print(P["best_epoch"](reg)<500)
print(is_null(P["predict_proba"](reg,[[7]])))
print(P["保存"](reg,"reg.hnn"))
var folds=P["層化分割"]([1,1,1,2,2,2,3,3,3],0.2,0.2,2)
print(len(folds[0])==3)
print(P["take"](features,[0,3,1])==[[1],[4],[2]])
print(P["行抽出"](targets,[2,1])==[7,5])
print(P["列抽出"](inputs,[1,0])[1]==[1,0])
""")
    assert result == ["真"] * 19, result
    result = run("""
var classifier=P["読込"]("分類.hnn")
print(P["predict"](classifier,[[0,0],[1,0]]))
var regressor=P["load"]("reg.hnn")
print(abs(P["predict"](regressor,[[9]])[0]-19)<0.1)
""")
    assert result == ["[3, 9]","真"], result
    import json
    cv = run("""
var cv=P["層化交差分割"](vector([1,2,1,2,1,2,1,2,1,2]),3,7)
print(cv)
print(cv==P["stratified_kfold"]([1,2,1,2,1,2,1,2,1,2],3,7))
print(P["group_kfold"]([1,2,2,1,3,3,3,4,5,5],3,7))
""")
    assert cv[1]=="真"
    for index in (0,2):
        folds=json.loads(cv[index])
        assert len(folds)==3 and sorted(i for _,test in folds for i in test)==list(range(10))
        for train,test in folds:
            assert test and sorted(train+test)==list(range(10))
            if index==0:
                assert {i%2 for i in test}=={0,1} and 3<=len(test)<=4
            else:
                groups=[1,2,2,1,3,3,3,4,5,5]
                assert not {groups[i] for i in train}.intersection(groups[i] for i in test)
    lines=(work/"reg.hnn").read_text().splitlines()
    lines[-1]="0 -1 -1"
    (work/"history.hnn").write_text("\n".join(lines))
    reject(['["load"]("history.hnn")','["群別交差分割"]([1,1,1],2,1)',
            '["stratified_kfold"]([1,2,2],2,1)','["group_kfold"]([1,2],1,0)'])
    (work / "short.hnn").write_bytes((work / "reg.hnn").read_bytes()[:80])
    (work / "bad.hnn").write_text("HNN1 4096 512 0 2 1 2048 0 1")
    reject(['["load"]("short.hnn")','["load"]("bad.hnn")','["load"]("missing")',
            '["fit_classifier"]([[1],[2]],[1,1],[])',
            '["fit_regressor"]([[1],[]],[1,2],[])',
            '["fit_classifier_valid"]([[1],[2]],[0,1],[],[[1]],[2])',
            '["fit_classifier"]([[1],[2]],[0,1],[["epochs",0]])',
            '["fit_regressor"]([[1]],[1],[["hidden",[2048,2048]]])',
            '["fit_regressor"]([[1]],[1],[["epochs",1],["反復数",1]])',
            '["take"]([4],[1])','["columns"]([[1,2]],[1,1])',
            '["stratified_split"]([0,1],0.2,0.2,42)'])
print("PASS nn: XOR, classification, regression, early stopping, reproducibility and reload")

# 末端配送：送达时间预估、派单和排班

个人学习项目，用 AI 编程工具完成。包裹记录是公开的真实数据，派单和排班是在电脑里做的仿真，没有在任何站点用过。

做了什么：用烟台 {{f"{overview['yt']['parcels'] / 10000:.1f}"}} 万条真实派送记录，预估一个包裹从接单到送达要多久；再把真实的一天放进仿真，比较几种派单办法和排班办法。

得到什么：在没参加训练的最后 {{overview['yt']['split']['final']['days']}} 天上，{{METHODS[summary['model']]}}平均差 {{f"{eta_final['cities']['yt']['methods'][summary['model']]['mean']['mae']:.1f}"}} 分钟，是几种方法里最小的，但只比最好的简单规则「{{METHODS[summary['simple']]}}」少 {{pct(summary['gain_over_simple'])}}，那条规则根本不用训练；换到件数少的吉林，反而是这条规则最好。仿真里，攒 {{dispatch_tuning['settings'][dispatch_tuning['best_together']]['every']}} 分钟一起派、没取走的可以改派，准时率 {{pct(dispatch_final['cases']['base']['table'][dispatch_final['best_together']]['on_time'])}}，比最好的「来一单派一单」高 {{f"{summary['together_on_time_points']:.1f}"}} 个百分点；换几组随机的停留时间、换没用过的日子再跑，高 {{f"{summary['together_on_time_low']:.1f} 到 {summary['together_on_time_high']:.1f}"}} 个。排班模型比「每个时段一样多」好得多，但和「上午都来，留一个人晚点来」这样的简单经验比，分不出高低。

最大的局限：预估还是很粗，要有九成把握，区间平均宽 {{f"{eta_final['cities']['yt']['methods'][summary['model']]['mean']['width'] / 60:.1f}"}} 小时，没法拿来对客户承诺几点到；仿真里快递员只送这些件、路程用直线乘系数，所以只能比较派法之间的高低，不能当成真实站点能省下的时间。

**[打开网页](https://luoaini1213.github.io/last-mile-eta-dispatch/)**（下载后双击 `docs/index.html` 也能开），不用联网。可以选一天和一个时段，看三种派法的路线和准时率（图上的三天是合成的，不是真实包裹）；也可以看几种预估方法差了多少。

![网页截图](docs/img/page.png)

## 数据是什么样的

LaDe-D 数据集，每一行是一个包裹：哪个快递员、几点接单、几点送到、地址（平移过的坐标）、区域和地点类型。主要用烟台，另用吉林检查结论换个城市还成不成立。

- 从接单到送达，中间的一半包裹用了 {{f"{overview['yt']['minutes']['p25']:.0f}"}} 到 {{f"{overview['yt']['minutes']['p75']:.0f}"}} 分钟，正中间是 {{f"{overview['yt']['minutes']['p50']:.0f}"}} 分钟。
- 公开之前做过筛选：同一个快递员相邻两次送达，最少隔 {{f"{overview['yt']['smallest_gap_between_deliveries']:.0f}"}} 分钟，一条例外都没有；快递员也是抽样的。所以真实的件数比这里多。
- {{pct(1 - overview['yt']['same_day_share'])}} 的包裹不是当天送到，或者时间有错。主要数字只算当天送到的，因为接单时没人知道哪件会过夜；把过夜的也算进去的数在 [docs/results.md](docs/results.md)。

## 一、多久能送到

按日期先后切三段：5 月 1 日到 8 月 17 日训练，到 9 月 23 日调参，最后到 10 月 31 日留着检验。只用接单那一刻已经知道的事：手上还有几件、今天送了几件、离地址多远、这个快递员过去四周的习惯。不会用到以后的送达时间，这一点有专门的检查：把某个时刻以后的送达时间全部改掉，之前的特征一个都不变（改了 {{leak_check['yt']['moments'] + leak_check['jl']['moments']}} 次，变了 {{leak_check['yt']['changed_values'] + leak_check['jl']['changed_values']}} 个）。

- **中位数表**：同一区域（或同一快递员）、同一小时接的件，过去一般用多久。
- **照平时的点**：这个快递员平时几点送到这个小区，减去现在的时间。
- **照附近的件**：过去四周，这个快递员在这个地址附近、差不多时候接的件，都是几点送到的，取正中间的那个点，减去现在的时间。离得越远、隔得越久、接单时间差得越多，算得越轻。
- **线性回归**：每个因素乘一个系数加起来，系数选得让误差总和最小。
- **梯度提升树**：先用一棵小决策树猜，再种一棵去猜还差多少，一棵棵加上去。
- **小网络**：给每个快递员、区域、地点类型各配一小串数（叫嵌入），和其他数拼在一起，过两层计算，输出三个数：偏早、居中、偏晚。

{{eta_table(eta_final['cities']['yt'])}}

{{eta_final['cities']['yt']['parcels']}} 件。小网络和梯度提升树是 5 个随机种子的平均，括号里是最低到最高。

- **一条不用训练的规则已经很强**。「照附近的件」比「照平时的点」少 {{f"{-eta_final['cities']['yt']['difference']['nearby - habit']['mean']:.1f}"}} 分钟。在它上面，线性回归只再少 {{f"{-eta_final['cities']['yt']['difference']['linear - nearby']['mean']:.1f}"}} 分钟，梯度提升树少 {{f"{-eta_final['cities']['yt']['difference']['trees - nearby']['mean']:.1f}"}} 分钟，小网络少 {{f"{-eta_final['cities']['yt']['difference']['network - nearby']['mean']:.1f}"}} 分钟（按天重抽样，95% 的可能在 {{f"{-eta_final['cities']['yt']['difference']['network - nearby']['interval'][1]:.1f} 到 {-eta_final['cities']['yt']['difference']['network - nearby']['interval'][0]:.1f}"}} 之间）。看「差在 30 分钟内」的比例，这条规则还是最高的。
- **习惯比当下的忙闲有用**。调参段上，去掉「过去四周的习惯」，梯度提升树的误差从 {{f"{eta_ablation['trees, everything']:.1f}"}} 变成 {{f"{eta_ablation['trees, no habits of the past weeks']:.1f}"}}；只去掉「附近的件」这一条，变成 {{f"{eta_ablation['trees, no similar past parcels']:.1f}"}}；去掉「今天手上几件、送了几件」，变成 {{f"{eta_ablation['trees, no state of the courier today']:.1f}"}}。
- **小网络比梯度提升树好一点点**，少 {{f"{-eta_final['cities']['yt']['difference']['network - trees']['mean']:.1f}"}} 分钟（95% 的可能在 {{f"{-eta_final['cities']['yt']['difference']['network - trees']['interval'][1]:.1f} 到 {-eta_final['cities']['yt']['difference']['network - trees']['interval'][0]:.1f}"}} 之间）。把快递员编号遮掉，它的误差从 {{f"{eta_ablation['network, everything']:.1f}"}} 变成 {{f"{eta_ablation['network, courier hidden']:.1f}"}}，几乎没变，说明给快递员配的那串数没帮上忙：他的习惯已经写在别的数里了。

**最后一段一共用了两次，要说清楚**。第一次还没有「照附近的件」，梯度提升树差 {{f"{eta_first_run['cities']['yt']['trees']['mae']:.1f}"}} 分钟，小网络 {{f"{eta_first_run['cities']['yt']['network']['mae']:.1f}"}} 分钟，当时以为比最好的简单规则少一成多。做完以后复核，发现这条不用训练的规则在同一段上差 {{f"{eta_final['cities']['yt']['methods']['nearby']['mean']['mae']:.1f}"}} 分钟，比它们都准。于是把它补进对照，也把同一条信息给了三种模型，在调参段上重新选设置，再跑第二次，就是上面这张表。规则里的三个尺度和模型的设置都只在调参段上选，但最后一段已经看过了，不能再说是「只看一次」的成绩。

哪里差，看接单时段：

{{group_table(eta_final['cities']['yt'], 'slot')}}

这张表只用第 1 个随机种子。一早接的件最难猜，因为要排在一整天的哪个位置还不知道。按手上件数分组，最难的是手上只有 1 到 3 件的时候（{{METHODS[summary['model']]}}差 {{f"{eta_final['cities']['yt']['groups'][summary['model']]['hand']['1 到 3 件']['mae']:.1f}"}} 分钟）：多半是一拨里最先扫进来的，后面还有多少件，那一刻看不到。

**换到吉林，结论变了**。同样的做法和参数，吉林只有 {{f"{overview['jl']['parcels'] / 10000:.1f}"}} 万条，最后一段只有 {{eta_final['cities']['jl']['parcels']}} 件：

{{eta_table(eta_final['cities']['jl'])}}

不用训练的「照附近的件」最好，三种模型都不如它，梯度提升树差得最多。吉林最后一段的件数少了很多，用时也变长了：梯度提升树在这里平均猜短了 {{f"{-eta_final['cities']['jl']['methods']['trees']['mean']['bias']:.0f}"}} 分钟。多半是因为模型记住的是训练那几个月的样子，而这条规则每天都跟着最近四周走。

## 二、派给谁，怎么排顺序

**仿真怎么搭**：取烟台件数最多的 3 个区域，各取最后一段里的 {{dispatch_final['region_days'] // 3}} 天，一共 {{dispatch_final['region_days']}} 个「区域日」、{{dispatch_final['parcels']}} 件。包裹按真实接单时间一件件出现，送到真实地址；人数是当天真实上班的人数。每件都要先回站点取。「准时」指接单后 4 小时内送到，这是假设。

从数据里量出来的参数：直线每公里 {{f"{sim_params['minutes_per_straight_km']:.1f}"}} 分钟；每停一次平均 {{f"{sim_params['stop_mean']:.0f}"}} 分钟，长短随机，调度员只知道平均数；路程是直线的 {{sim_params['road_factor']}} 倍，来自 {{f"{detour['factor_trips'] / 10000:.0f}"}} 万段快递员轨迹。每次回站点取件 {{f"{sim_params['load_minutes']:.0f}"}} 分钟是假设。

**路线都用插入法排**：来了新件，在快递员现有路线的每个空档都试一下，放在总代价增加最少的地方。总代价是所有件从接单到送达的分钟数，加上超时的分钟数乘权重，加上快递员在路上的分钟数。

**攒单派**：每隔几分钟，把等着的件一起考虑。5 件以内用整数规划：每一列是「某个人拿某一组件」，每件恰好在一个选中的组里，每人最多一组，总代价最小。件多了列不完，改用启发式（一步步试出来的好办法，不保证最好）：先派「错过最合适的人损失最大」的那件，全部派完再逐件试着挪到更好的位置。

{{rule_table(dispatch_final['cases']['base'], ['recorded', 'nearest', 'fewest', 'same_way', 'soonest', 'cheapest', 'together', 'together again'])}}

「忙闲差」是每人工作分钟数的标准差，越小越平均。

- **大头在于看清代价，不在于攒单**。从「手上件最少」换成「代价增加最少」，准时率高 {{f"{100 * (dispatch_final['cases']['base']['table']['cheapest']['on_time'] - dispatch_final['cases']['base']['table']['fewest']['on_time']):.1f}"}} 个百分点，每人少跑 {{f"{dispatch_final['cases']['base']['table']['fewest']['km'] - dispatch_final['cases']['base']['table']['cheapest']['km']:.0f}"}} 公里。在这上面再攒单和改派，准时率高 {{f"{summary['together_on_time_points']:.1f}"}} 个百分点（按区域日重抽样，95% 的可能在 {{f"{100 * dispatch_final['cases']['base']['together_minus']['cheapest']['on_time']['interval'][0]:.1f} 到 {100 * dispatch_final['cases']['base']['together_minus']['cheapest']['on_time']['interval'][1]:.1f}"}} 之间），平均用时只少 {{f"{-dispatch_final['cases']['base']['together_minus']['cheapest']['minutes']['mean']:.1f}"}} 分钟，每人行程几乎一样。
- **排顺序很要紧**。同样派给手上件最少的人，按先接先送的顺序走，准时率只有 {{pct(dispatch_final['cases']['base']['table']['fewest in order']['on_time'])}}；换成插入法，{{pct(dispatch_final['cases']['base']['table']['fewest']['on_time'])}}。
- **照真实记录派，跑得最少**，每人 {{f"{dispatch_final['cases']['base']['table']['recorded']['km']:.0f}"}} 公里，因为真实站点基本是一人管一片。但各人忙闲差得多，准时率低。真实的人还有别的活和约定，这里看不到，不能说真实派得不好。
- **不是整数规划的功劳**。{{ip_share['decisions']}} 次派单决策里，只有 {{ip_share['by_programme']}} 次在 5 件以内、由整数规划来定，其中 {{ip_share['one_parcel']}} 次手上只有 1 件。全部改用启发式，准时率是 {{pct(ip_share['on_time_quick_only'])}}，几乎一样。整数规划在这里主要用来量启发式离最好还差多少。
- **启发式够用**。在 {{sum(v['moments'] for v in ip_gap.values())}} 个随机时刻，各拿 4、6、8 件新单，和整数规划比，启发式的总代价多 {{"、".join(pct(v['quick_extra'], 2) for v in ip_gap.values())}}；一件件派则多 {{"、".join(pct(v['one_by_one_extra']) for v in ip_gap.values())}}。

**预估错了还成不成立**：

| 情况 | 最好的马上派，准时率 | 攒单加改派，准时率 | 最好的马上派，平均用时 | 攒单加改派，平均用时 |
|---|---|---|---|---|
{{[f"| {name} | {pct(dispatch_final['cases'][c]['table'][dispatch_final['best_at_once']]['on_time'])} | {pct(dispatch_final['cases'][c]['table'][dispatch_final['best_together']]['on_time'])} | {dispatch_final['cases'][c]['table'][dispatch_final['best_at_once']]['minutes']:.0f} | {dispatch_final['cases'][c]['table'][dispatch_final['best_together']]['minutes']:.0f} |" for c, name in CASES.items()]}}

{{"预估错 20% 的三种情况，先后都没有倒过来。" if not summary['flips'] else "预估错 20% 时，先后有倒过来的：" + "、".join(summary['flips']) + "。"}}整体高估或低估，对派法影响很小，因为比的是谁更合适，大家一起错，先后不变。「每人各有快慢」那一行，领先的区间下端是 {{f"{100 * dispatch_final['cases']['each']['together_minus']['cheapest']['on_time']['interval'][0]:.1f}"}}，不能算有把握。

**换一组随机数、换一些日子**：上面都是同一组随机的停留时间。设置不变，再跑几遍：

| | 区域日 | 最好的马上派，准时率 | 攒单加改派，准时率 | 高几个百分点（95% 的可能） |
|---|---|---|---|---|
| 上面的主要结果 | {{dispatch_final['region_days']}} | {{pct(dispatch_final['cases']['base']['table'][dispatch_final['best_at_once']]['on_time'])}} | {{pct(dispatch_final['cases']['base']['table'][dispatch_final['best_together']]['on_time'])}} | {{f"{summary['together_on_time_points']:.1f}（{100 * dispatch_final['cases']['base']['together_minus']['cheapest']['on_time']['interval'][0]:.1f} 到 {100 * dispatch_final['cases']['base']['together_minus']['cheapest']['on_time']['interval'][1]:.1f}）"}} |
{{[f"| {('换一组停留时间，第 ' + str(i + 1) + ' 组') if n.startswith('draw') else '最后一段里没用过的 ' + str(v['region_days'] // 3) + ' 天'} | {v['region_days']} | {pct(v[dispatch_more['at_once']])} | {pct(v[dispatch_more['together']])} | {100 * v['on_time']['mean']:.1f}（{100 * v['on_time']['interval'][0]:.1f} 到 {100 * v['on_time']['interval'][1]:.1f}） |" for i, (n, v) in enumerate(dispatch_more['cases'].items())]}}

每一遍都是攒单加改派好，但多数时候没有 {{f"{summary['together_on_time_points']:.1f}"}} 个百分点那么多。

第一问的模型没有直接接进仿真。它学的是「照现在的派法，这个人这个点接的件一般多久到」，换一种派法，它就没见过了。仿真里用的是路程加停留时间。

## 三、每个时段要几个人

用第一个仿真日之前四周的平均单量，算出每小时要干多少分钟的活。整数规划决定每种班次排几个人：4 小时、6 小时，或者 9 小时中间休 1 小时；每小时接的活，最晚在 3 小时后的那个小时干完；总上班小时最少。对照有三个，上班小时都不少于它：每个时段人数一样；所有人都上同一个班次（哪个班次最好，在调参段上挑，挑出来是 {{staffing_tuning['one_shift_chosen'].split('-')[0]}} 点到 {{staffing_tuning['one_shift_chosen'].split('-')[1]}} 点）；同上，但留 {{staffing_tuning['late_shift'][staffing_tuning['late_shift_chosen']]['late']}} 个人 {{staffing_tuning['late_shift'][staffing_tuning['late_shift_chosen']]['start']}} 点才来，上同样长的班（几个人、几点来，也在调参段上挑）。同样的 {{dispatch_final['region_days']}} 个区域日，同样的派法：

| 排法 | 上班小时（含加班） | 准时率 | 送到的件平均用时（分钟） | 当天没人送的件 |
|---|---|---|---|---|
{{[f"| {name} | {staffing['all'][k]['paid']:.1f} | {pct(staffing['all'][k]['on_time'])} | {staffing['all'][k]['minutes']:.0f} | {staffing['all'][k]['left']:.1f} |" for k, name in (("planned", "按单量排"), ("one", "所有人同一个班次"), ("late", "同一个班次，留一个人晚点来"), ("flat", "每个时段一样多"))]}}

都是一个区域一天的平均。没人送的件算不准时。

- **每个时段一样多，输得很远**：准时率低 {{f"{summary['staffing_points']:.1f}"}} 个百分点，加班还多。烟台的件集中在上午 9 点到 12 点，下午放那么多人没有活干。
- **和「所有人同一个班次」比，几乎打平**：准时率差 {{f"{summary['staffing_points_one']:.1f}"}} 个百分点，95% 的可能在 {{f"{100 * staffing['difference_one']['on_time']['interval'][0]:.1f} 到 {100 * staffing['difference_one']['on_time']['interval'][1]:.1f}"}} 之间，上班小时少 {{f"{-staffing['difference_one']['paid']['mean']:.1f}"}}。三个区域里，只有件数最多的那个区域排班模型明显更好（{{pct(staffing['regions']['111']['planned']['on_time'])}} 对 {{pct(staffing['regions']['111']['one']['on_time'])}}），另外两个反而是同一个班次略好。
- 两种排法的差别在下午：同一个班次平均每天有 {{f"{staffing['all']['one']['left']:.0f}"}} 件是下班以后才来的，当天没人送；按单量排会留一到三个人到晚上。代价是上午的人少一点，送到的件平均慢 {{f"{staffing['difference_one']['minutes']['mean']:.0f}"}} 分钟。
- **留一个人晚点来，就补上了**：没人送的件也降到 {{f"{staffing['all']['late']['left']:.1f}"}}，准时率 {{pct(staffing['all']['late']['on_time'])}}，排班模型比它差 {{f"{-100 * staffing['difference_late']['on_time']['mean']:.1f}"}} 个百分点（95% 的可能在 {{f"{100 * staffing['difference_late']['on_time']['interval'][0]:.1f} 到 {100 * staffing['difference_late']['on_time']['interval'][1]:.1f}"}} 之间，含 0，分不清），上班小时少 {{f"{-staffing['difference_late']['paid']['mean']:.1f}"}}。
- 所以在这几个区域，排班模型没有赢过一条能口头说清的经验。它的用处是单量变了能马上重算：上午到底要几个人、下午要留几个人。

## 四、手上件数多，会慢多少

这一问是看历史记录推算的，不是做实验，不能当因果定论。

单位是「一拨」：一个快递员连续接的一批件，中间不断开 30 分钟以上。一共 {{load_effect['waves']}} 拨。看一拨里多一件，这一拨平均晚几分钟送到。

- 直接比，件多的那些拨反而更快（每多一件少 {{f"{-load_effect['real']['naive']:.1f}"}} 分钟）。这说明不了件多更快：件多的那些拨，人和时段本来就不一样。
- **控制变量的回归**：只在同一个快递员、同一小时里比，再扣掉距离、时间、地点类型的影响。每多一件，平均晚 {{f"{load_effect['real']['regression']['minutes_per_parcel']:.1f}"}} 分钟（95% 区间 {{f"{load_effect['real']['regression']['interval'][0]:.1f} 到 {load_effect['real']['regression']['interval'][1]:.1f}"}}）。
- **匹配**：给每一拨「比平时多」的，找同一个人、同一小时、其他条件最像的一拨「不比平时多」的来比。每多一件，平均晚 {{f"{load_effect['real']['matching']['minutes_per_parcel']:.1f}"}} 分钟（{{f"{load_effect['real']['matching']['interval'][0]:.1f} 到 {load_effect['real']['matching']['interval'][1]:.1f}"}}，{{load_effect['real']['matching']['pairs']}} 对）。

区间是把快递员整个重抽样算的，因为同一个人的几十天不能当成互不相干。这样算，匹配的区间含 0，回归的下端也贴着 0。只能说：条件相近的两拨比，件多的那拨可能略晚一点，每件大约半分钟到一分半钟，也可能没有差别。

先在答案已知的合成数据上试过：每多一件晚 5 分钟，该记录的都记录了，回归估出 {{f"{load_effect['made_up']['everything recorded']['regression']['mean']:.2f}"}}，匹配估出 {{f"{load_effect['made_up']['everything recorded']['matching']['mean']:.2f}"}}，什么都不控制是 {{f"{load_effect['made_up']['everything recorded']['naive']['mean']:.1f}"}}。再故意藏起来一个没人记录的因素（比如当天下大雨，件多、又送得慢），两种办法都偏到 {{f"{load_effect['made_up']['something not recorded']['regression']['mean']:.1f}"}} 左右。真实数据里有没有这种因素，没法知道，所以这里不能当因果定论。

## 不好的结果和局限

- 训练出来的模型，只比一条不用训练的规则好一点点；在小城市，三种模型都不如它。第一次检验时漏掉了这条规则，把模型的好处说大了。
- 九成把握的区间平均宽 {{f"{eta_final['cities']['yt']['methods'][summary['model']]['mean']['width'] / 60:.1f}"}} 小时，没有实际承诺的价值。真实的送达时间还取决于快递员自己的安排、客户约的时间、取件任务，这些数据里都没有。
- 对训练段里没有的快递员，{{METHODS[summary['model']]}}的误差是 {{f"{eta_final['cities']['yt']['groups'][summary['model']]['courier']['训练段里没有的快递员']['mae']:.1f}"}} 分钟，见过的是 {{f"{eta_final['cities']['yt']['groups'][summary['model']]['courier']['训练段里有的快递员']['mae']:.1f}"}}；区间盖住 {{pct(eta_final['cities']['yt']['groups'][summary['model']]['courier']['训练段里没有的快递员']['cover'])}}。
- 攒单派的好处不大。平均用时只少 {{pct(summary['together_minutes_share'])}}，{{dispatch_final['region_days']}} 个区域日里有 {{dispatch_final['region_days'] - dispatch_final['cases']['base']['together_minus']['cheapest']['days_better']}} 个，平均用时并没有更短。每人各有快慢的时候，准时率只高 {{f"{100 * dispatch_final['cases']['each']['together_minus']['cheapest']['on_time']['mean']:.1f}"}} 个百分点。
- 好处从哪来，分得不太清。在调参段上，一起考虑但每分钟就派一次，准时率 {{pct(dispatch_tuning['settings']['together every=1 late=0']['on_time'])}}，和马上派的 {{pct(dispatch_tuning['settings']['cheapest late=0']['on_time'])}} 几乎一样；攒到 5 分钟才到 {{pct(dispatch_tuning['settings']['together every=5 late=0']['on_time'])}}。最终检验段上，「没取走的可以改派」只比单纯攒单多 {{f"{100 * dispatch_final['cases']['base']['together_minus']['together']['on_time']['mean']:.1f}"}} 个百分点，可能是偶然。
- 事先写好的九条失败标准，触发了 {{sum(summary['failed'].values())}} 条：{{"；".join(k[2:] for k, v in summary['failed'].items() if v)}}。
- 仿真做了很多简化：路程是直线乘系数，没有真实道路和电梯；快递员只送这些件，不吃饭、没有取件任务；一次能带多少件没有上限；所有件都从一个站点出。
- 每停一次的分钟数偏长，因为公开数据删掉了隔得太近的记录。
- 整数规划的「最好」，是在每人每组只算一条路线的候选里最好，不是所有可能路线里最好。

## 怎么知道没有算错

- 每一份派单记录（{{dispatch_final['checked']['days']}} 份）都过一个单独写的检查程序 `src/lastmile/check.py`，它不引用仿真代码，自己核对每件送一次、先取后送、时间不重叠、行程和用时加得起来。不合格的 {{dispatch_final['checked']['wrong']}} 份。
- 小题目上，整数规划的结果和逐个枚举一致；排班也是。
- 故意改坏代码 {{mutation['total']}} 处，测试抓住了 {{mutation['caught']}} 处（`results/mutation.json`）。第一轮漏掉过 7 处：其中 6 处补了测试，另一处改了等于没改，换成了别的改法。复核时另外改坏 12 处，又漏掉 3 处，也补了测试，并把这些改法加进了清单。
- 把第 1 问的最终检验和第 2 问的基本情况原样重跑了一遍，只为核对：{{len(eta_recheck['rows'])}} 行平均差，最多差 {{f"{eta_recheck['largest_difference']:.2f}"}} 分钟；{{dispatch_recheck['days']}} 份派单记录，不一样的 {{dispatch_recheck['different']}} 份。
- 评价办法和失败标准先提交，再跑结果；之后改了什么、为什么改，都记在 [docs/design.md](docs/design.md) 最后一节。

## 怎么运行

```bash
python -m pip install -r requirements.txt            # Python 3.11
python -m pip install -r requirements-torch.txt      # 小网络用，CPU 版
python -m pytest                                     # 测试，不需要原始数据
python scripts/download_data.py --tracks             # 下载原始数据并核对 SHA-256
python scripts/reproduce.py                          # 补齐缺少的结果，从头算约两个小时
```

| 文件 | 内容 |
|---|---|
| `src/lastmile/features.py` | 接单那一刻知道的事 |
| `src/lastmile/eta.py` | 七种预估方法和评分 |
| `src/lastmile/sim.py` | 一天的仿真、插入法 |
| `src/lastmile/policies.py` | 派单规则、整数规划、启发式 |
| `src/lastmile/staffing.py` | 排班的整数规划 |
| `src/lastmile/effect.py` | 第四问的回归和匹配 |
| `src/lastmile/check.py` | 单独的检查程序 |

## 数据来源和许可

派送记录和轨迹来自 [LaDe-D](https://huggingface.co/datasets/Cainiao-AI/LaDe-D) 和 [LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe)，论文 LaDe: The First Comprehensive Last-mile Delivery Dataset from Industry，[arXiv 2306.10675](https://arxiv.org/abs/2306.10675)。数据集页面写的许可是 Apache-2.0，论文写的是 CC BY-NC 4.0，两处对不上，这里按更严的后一种对待：只用于学习，不做商业用途，原始数据不进仓。仓里和网页上不含任何一条原始记录，只有算出来的汇总；网页图上的三天是合成的。详细情况见 [docs/sources.md](docs/sources.md)。本仓自己写的代码用 MIT 许可。

## English summary

A personal learning project, built with AI coding tools, on the public LaDe-D delivery records. Dispatching and staffing are computer simulations; nothing was used at a real station.

- **Built**: accept-to-delivery time prediction with seven methods (two tables of medians, two rules based on the hour at which the courier usually comes by, linear regression, LightGBM, a small PyTorch network with embeddings) on a split by date, with a check that no feature looks ahead; a replay of real days in which eight dispatch rules share one insertion heuristic, including batching with a set-partitioning integer programme for small batches; an integer programme for shifts; regression and matching for the effect of load, tested first on data with a known answer; a stand-alone checker of every simulated day; an offline page.
- **Found**: on the final {{overview['yt']['split']['final']['days']}} days in Yantai, the network has a mean absolute error of {{f"{eta_final['cities']['yt']['methods']['network']['mean']['mae']:.1f}"}} minutes, boosted trees {{f"{eta_final['cities']['yt']['methods']['trees']['mean']['mae']:.1f}"}}, linear regression {{f"{eta_final['cities']['yt']['methods']['linear']['mean']['mae']:.1f}"}}. That is only {{pct(summary['gain_over_simple'])}} better than an untrained rule ({{f"{eta_final['cities']['yt']['methods']['nearby']['mean']['mae']:.1f}"}}): the median hour at which this courier reached similar parcels near this address in the last four weeks. In the smaller city of Jilin that rule is the best of all ({{f"{eta_final['cities']['jl']['methods']['nearby']['mean']['mae']:.1f}"}}). The rule was missing in a first run on the same days (see results/eta_first_run.json), so the final days were used twice. In the simulation, deciding every {{dispatch_tuning['settings'][dispatch_tuning['best_together']]['every']}} minutes with reassignment delivers {{pct(dispatch_final['cases']['base']['table'][dispatch_final['best_together']]['on_time'])}} within four hours, against {{pct(dispatch_final['cases']['base']['table'][dispatch_final['best_at_once']]['on_time'])}} for the best immediate rule; with other random stop times and on other days the lead is {{f"{summary['together_on_time_low']:.1f} to {summary['together_on_time_high']:.1f}"}} points. Most of these decisions are made by the heuristic, not by the integer programme. The staffing programme beats an even level through the day by {{f"{summary['staffing_points']:.1f}"}} points, but is statistically level with putting everybody on one morning shift, with or without one person who starts later.
- **Limits**: 90% bands are about {{f"{eta_final['cities']['yt']['methods'][summary['model']]['mean']['width'] / 60:.1f}"}} hours wide, too wide to promise a time to a customer; straight-line distances times a factor, no other work for the couriers and no vehicle capacity in the simulation; couriers are a sample and close deliveries were removed before publication. The dataset pages say Apache-2.0 while the paper says CC BY-NC 4.0; the stricter one is followed here.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# 页面配置
st.set_page_config(
    page_title="学生成绩分析与预测系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 简化的CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    /* 侧边栏样式 */
    section[data-testid="stSidebar"] {
        background-color: #2e2e2e !important;
    }
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    .nav-header {
        color: #f0a500 !important;
        font-size: 1.3rem !important;
        font-weight: bold !important;
        margin-bottom: 1.5rem !important;
    }
    
    /* Radio按钮样式 - 增加间距 */
    .stRadio > div {
        gap: 2rem !important;
    }
    
    .stRadio > div > label {
        padding: 1.2rem 0 !important;
        margin-bottom: 1rem !important;
        font-size: 1.1rem !important;
    }
</style>
""", unsafe_allow_html=True)

# 数据加载函数
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('student_data_adjusted_rounded.csv')
        return df
    except FileNotFoundError:
        st.error("数据文件未找到，请确保 student_data_adjusted_rounded.csv 文件存在")
        return None

# 模型训练函数
@st.cache_resource
def train_prediction_model():
    """训练并缓存预测模型"""
    df = load_data()
    if df is not None:
        X = df[['每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率']]
        y = df['期末考试分数']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        rf_model.fit(X_train, y_train)
        
        rf_test_pred = rf_model.predict(X_test)
        rf_r2 = r2_score(y_test, rf_test_pred)
        
        return rf_model, rf_r2
    return None, None

# 主标题
st.markdown('<h1 class="main-header">🎓 学生成绩分析与预测系统</h1>', unsafe_allow_html=True)

# 侧边栏
with st.sidebar:
    st.markdown('<div class="nav-header">🎓 导航菜单</div>', unsafe_allow_html=True)
    
    page_options = {
        "项目介绍": "项目概述",
        "专业数据分析": "数据分析", 
        "成绩预测": "成绩预测"
    }
    
    page_key = st.radio(
        "选择功能模块",
        options=list(page_options.keys()),
        key="page_selector",
        label_visibility="collapsed"
    )
    
    page = page_options[page_key]

# 加载数据
df = load_data()

if df is not None:
    if page == "项目概述":
        st.markdown('<h2 class="section-header">📋 项目概述</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f"""
            本系统基于 **{len(df):,} 名学生** 的真实学习数据，构建了一个全面的学生成绩分析与预测平台。
            
            **数据概况：**
            - 📊 **学生规模**：{len(df):,} 名学生
            - 🎓 **专业覆盖**：{df['专业'].nunique()} 个专业
            - 📈 **平均成绩**：期末 {df['期末考试分数'].mean():.1f} 分，期中 {df['期中考试分数'].mean():.1f} 分
            - ⏰ **学习投入**：平均每周 {df['每周学习时长（小时）'].mean():.1f} 小时
            - 📋 **学习态度**：出勤率 {df['上课出勤率'].mean():.1%}，作业完成率 {df['作业完成率'].mean():.1%}
            
            **核心发现：**
            - 🔍 期中成绩是最强预测因子
            - 📚 学习时长与成绩呈正相关
            - 🏆 优秀学生（≥90分）占比 {len(df[df['期末考试分数'] >= 90]) / len(df) * 100:.1f}%
            - ⚠️ 需要关注的学生（<60分）占比 {len(df[df['期末考试分数'] < 60]) / len(df) * 100:.1f}%
            """)
        
        with col2:
            # 期末成绩分布
            fig = px.histogram(df, x='期末考试分数', nbins=25, 
                             title=f'期末成绩分布 (n={len(df):,})', 
                             color_discrete_sequence=['#4472C4'])
            fig.update_layout(height=280, showlegend=False)
            fig.add_vline(x=df['期末考试分数'].mean(), line_dash="dash", 
                         line_color="red", annotation_text=f"平均分: {df['期末考试分数'].mean():.1f}")
            st.plotly_chart(fig, width='stretch')
            
            # 各专业平均成绩
            major_avg = df.groupby('专业')['期末考试分数'].mean().reset_index()
            major_avg = major_avg.sort_values('期末考试分数', ascending=True)
            fig2 = px.bar(major_avg, x='期末考试分数', y='专业',
                         title='各专业平均成绩对比',
                         color_discrete_sequence=['#70AD47'])
            fig2.update_layout(height=280, showlegend=False)
            st.plotly_chart(fig2, width='stretch')
        
        # 关键指标
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("学生总数", f"{len(df):,}", "完整数据集")
        with col2:
            avg_score = df['期末考试分数'].mean()
            st.metric("平均期末成绩", f"{avg_score:.1f}分", f"标准差 {df['期末考试分数'].std():.1f}")
        with col3:
            excellent_rate = len(df[df['期末考试分数'] >= 90]) / len(df) * 100
            st.metric("优秀率", f"{excellent_rate:.1f}%", f"{len(df[df['期末考试分数'] >= 90]):,} 名学生")
        with col4:
            avg_study_hours = df['每周学习时长（小时）'].mean()
            st.metric("平均学习时长", f"{avg_study_hours:.1f}小时/周", "学习投入度指标")
        
        # 项目目标部分
        st.markdown("---")
        st.markdown('<h3 style="color: #ff7f0e; margin-top: 2rem;">🎯 项目目标</h3>', unsafe_allow_html=True)
        
        # 三列布局展示目标
        goal_col1, goal_col2, goal_col3 = st.columns(3)
        
        with goal_col1:
            st.markdown(f"""
            <div style="padding: 25px; height: 200px; margin: 10px;">
                <div style="display: flex; align-items: center; margin-bottom: 15px;">
                    <div style="width: 8px; height: 8px; background: #e74c3c; border-radius: 50%; margin-right: 10px;"></div>
                    <h4 style="color: #e74c3c; margin: 0; font-size: 1rem;">目标一</h4>
                </div>
                <h5 style="color: #2c3e50; margin-bottom: 15px; font-size: 1.1rem; font-weight: bold;">数据驱动教学优化</h5>
                <ul style="color: #5a6c7d; font-size: 0.85rem; line-height: 1.6; list-style: none; padding: 0;">
                    <li>• 分析 {len(df):,} 名学生学习模式</li>
                    <li>• 识别影响成绩关键因素</li>
                    <li>• 为 {df['专业'].nunique()} 个专业提供定制建议</li>
                    <li>• 提升整体教学质量</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with goal_col2:
            high_risk_count = len(df[df['期末考试分数'] < 60])
            st.markdown(f"""
            <div style="padding: 25px; height: 200px; margin: 10px;">
                <div style="display: flex; align-items: center; margin-bottom: 15px;">
                    <div style="width: 8px; height: 8px; background: #e74c3c; border-radius: 50%; margin-right: 10px;"></div>
                    <h4 style="color: #e74c3c; margin: 0; font-size: 1rem;">目标二</h4>
                </div>
                <h5 style="color: #2c3e50; margin-bottom: 15px; font-size: 1.1rem; font-weight: bold;">智能预警与干预</h5>
                <ul style="color: #5a6c7d; font-size: 0.85rem; line-height: 1.6; list-style: none; padding: 0;">
                    <li>• 预测学生成绩趋势</li>
                    <li>• 识别 {high_risk_count:,} 名风险学生</li>
                    <li>• 制定个性化学习方案</li>
                    <li>• 降低学业失败率</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with goal_col3:
            excellent_count = len(df[df['期末考试分数'] >= 90])
            st.markdown(f"""
            <div style="padding: 25px; height: 200px; margin: 10px;">
                <div style="display: flex; align-items: center; margin-bottom: 15px;">
                    <div style="width: 8px; height: 8px; background: #e74c3c; border-radius: 50%; margin-right: 10px;"></div>
                    <h4 style="color: #e74c3c; margin: 0; font-size: 1rem;">目标三</h4>
                </div>
                <h5 style="color: #2c3e50; margin-bottom: 15px; font-size: 1.1rem; font-weight: bold;">卓越学生培养</h5>
                <ul style="color: #5a6c7d; font-size: 0.85rem; line-height: 1.6; list-style: none; padding: 0;">
                    <li>• 分析 {excellent_count:,} 名优秀学生特征</li>
                    <li>• 推广成功学习模式</li>
                    <li>• 提升学习效率</li>
                    <li>• 培养更多优秀人才</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        # 技术架构部分
        st.markdown("---")
        st.markdown('<h3 style="color: #ff7f0e; margin-top: 2rem;">🔧 技术架构</h3>', unsafe_allow_html=True)
        
        # 四列布局展示技术架构
        tech_col1, tech_col2, tech_col3, tech_col4 = st.columns(4)
        
        with tech_col1:
            st.markdown("""
            <div style="padding: 25px; text-align: center; height: 160px; margin: 10px;">
                <h4 style="color: #e74c3c; margin-bottom: 20px; font-size: 1.1rem;">前端框架</h4>
                <div style="font-size: 2.5rem; margin: 15px 0;">💻</div>
                <p style="color: #2c3e50; font-weight: bold; margin: 8px 0; font-size: 1rem;">Streamlit</p>
                <p style="color: #5a6c7d; font-size: 0.8rem; margin: 0;">交互式Web应用框架</p>
            </div>
            """, unsafe_allow_html=True)
        
        with tech_col2:
            st.markdown("""
            <div style="padding: 25px; text-align: center; height: 160px; margin: 10px;">
                <h4 style="color: #e74c3c; margin-bottom: 20px; font-size: 1.1rem;">数据处理</h4>
                <div style="font-size: 2.5rem; margin: 15px 0;">📊</div>
                <p style="color: #2c3e50; font-weight: bold; margin: 4px 0; font-size: 0.9rem;">Pandas</p>
                <p style="color: #2c3e50; font-weight: bold; margin: 4px 0; font-size: 0.9rem;">NumPy</p>
                <p style="color: #5a6c7d; font-size: 0.8rem; margin: 0;">数据分析与处理</p>
            </div>
            """, unsafe_allow_html=True)
        
        with tech_col3:
            st.markdown("""
            <div style="padding: 25px; text-align: center; height: 160px; margin: 10px;">
                <h4 style="color: #e74c3c; margin-bottom: 20px; font-size: 1.1rem;">可视化</h4>
                <div style="font-size: 2.5rem; margin: 15px 0;">📈</div>
                <p style="color: #2c3e50; font-weight: bold; margin: 4px 0; font-size: 0.9rem;">Plotly</p>
                <p style="color: #2c3e50; font-weight: bold; margin: 4px 0; font-size: 0.9rem;">Matplotlib</p>
                <p style="color: #5a6c7d; font-size: 0.8rem; margin: 0;">交互式图表展示</p>
            </div>
            """, unsafe_allow_html=True)
        
        with tech_col4:
            st.markdown("""
            <div style="padding: 25px; text-align: center; height: 160px; margin: 10px;">
                <h4 style="color: #e74c3c; margin-bottom: 20px; font-size: 1.1rem;">机器学习</h4>
                <div style="font-size: 2.5rem; margin: 15px 0;">🤖</div>
                <p style="color: #2c3e50; font-weight: bold; margin: 8px 0; font-size: 1rem;">Scikit-Learn</p>
                <p style="color: #5a6c7d; font-size: 0.8rem; margin: 0;">随机森林预测模型</p>
            </div>
            """, unsafe_allow_html=True)

    elif page == "数据分析":
        st.markdown('<h2 class="section-header">📊 专业数据分析</h2>', unsafe_allow_html=True)
        
        # 1. 各专业统计数据表
        st.markdown("### 1. 各专业统计数据表")
        major_stats = df.groupby('专业').agg({
            '每周学习时长（小时）': 'mean',
            '期中考试分数': 'mean',
            '期末考试分数': 'mean'
        }).round(2)
        major_stats.columns = ['每周平均学时', '期中考试平均分', '期末考试平均分']
        major_stats = major_stats.reset_index()
        st.dataframe(major_stats, width='stretch')
        
        # 左右分栏
        main_left, main_right = st.columns([2, 1])
        
        with main_left:
            # 2. 性别比例双层柱状图
            st.markdown("### 2. 各专业男女性别比例")
            gender_stats = df.groupby(['专业', '性别']).size().reset_index(name='人数')
            fig_gender = px.bar(gender_stats, x='专业', y='人数', color='性别',
                               title='各专业男女性别比例分布',
                               color_discrete_map={'男': '#4472C4', '女': '#E15759'},
                               barmode='group')
            fig_gender.update_xaxes(tickangle=45)
            fig_gender.update_layout(height=300)
            st.plotly_chart(fig_gender, width='stretch')
            
            # 3. 期中期末成绩折线图
            st.markdown("### 3. 各专业期中期末成绩对比")
            score_data = df.groupby('专业').agg({
                '期中考试分数': 'mean',
                '期末考试分数': 'mean'
            }).reset_index()
            
            fig_line = go.Figure()
            fig_line.add_trace(go.Scatter(
                x=score_data['专业'], y=score_data['期中考试分数'],
                mode='lines+markers', name='期中考试分数',
                line=dict(color='#70AD47', width=3), marker=dict(size=8)
            ))
            fig_line.add_trace(go.Scatter(
                x=score_data['专业'], y=score_data['期末考试分数'],
                mode='lines+markers', name='期末考试分数',
                line=dict(color='#FFC000', width=3), marker=dict(size=8)
            ))
            fig_line.update_layout(
                title='各专业期中期末成绩趋势对比',
                xaxis_title='专业', yaxis_title='平均分数',
                height=300, xaxis_tickangle=45
            )
            st.plotly_chart(fig_line, width='stretch')
            
            # 4. 出勤率单层柱状图
            st.markdown("### 4. 各专业平均上课出勤率")
            attendance_stats = df.groupby('专业')['上课出勤率'].mean().reset_index()
            attendance_stats['出勤率百分比'] = attendance_stats['上课出勤率'] * 100
            attendance_stats = attendance_stats.sort_values('出勤率百分比', ascending=False)
            
            fig_attendance = px.bar(attendance_stats, x='专业', y='出勤率百分比',
                                   title='各专业平均上课出勤率',
                                   color_discrete_sequence=['#70AD47'])
            fig_attendance.update_xaxes(tickangle=45)
            fig_attendance.update_layout(height=300)
            fig_attendance.update_yaxes(title='出勤率 (%)')
            
            for i, row in attendance_stats.iterrows():
                fig_attendance.add_annotation(
                    x=row['专业'], y=row['出勤率百分比'],
                    text=f"{row['出勤率百分比']:.1f}%",
                    showarrow=False, yshift=10
                )
            st.plotly_chart(fig_attendance, width='stretch')
        
        with main_right:
            st.markdown("<br><br><br><br><br><br>", unsafe_allow_html=True)
            
            # 性别比例数据
            st.markdown("### 性别比例数据")
            gender_detail = df.groupby(['专业', '性别']).size().unstack(fill_value=0)
            gender_detail['男性比例'] = (gender_detail['男'] / (gender_detail['男'] + gender_detail['女']) * 100).round(1)
            gender_detail['女性比例'] = (gender_detail['女'] / (gender_detail['男'] + gender_detail['女']) * 100).round(1)
            gender_display = gender_detail[['男', '女', '男性比例', '女性比例']].reset_index()
            st.dataframe(gender_display, width='stretch', height=200)
            
            # 详细统计数据
            st.markdown("### 详细统计数据")
            detailed_stats = df.groupby('专业').agg({
                '每周学习时长（小时）': 'mean',
                '上课出勤率': 'mean',
                '期中考试分数': 'mean',
                '期末考试分数': 'mean',
                '学号': 'count'
            }).round(2)
            detailed_stats.columns = ['学时', '出勤率', '期中', '期末', '人数']
            st.dataframe(detailed_stats, width='stretch', height=200)
            
            # 出勤率排名
            st.markdown("### 出勤率排名")
            attendance_ranking = df.groupby('专业')['上课出勤率'].mean().reset_index()
            attendance_ranking['出勤率百分比'] = (attendance_ranking['上课出勤率'] * 100).round(1)
            attendance_ranking = attendance_ranking.sort_values('出勤率百分比', ascending=False)
            attendance_ranking['排名'] = range(1, len(attendance_ranking) + 1)
            ranking_display = attendance_ranking[['排名', '专业', '出勤率百分比']].copy()
            ranking_display.columns = ['排名', '专业', '出勤率(%)']
            st.dataframe(ranking_display, width='stretch', height=200)
        
        # 5. 大数据管理专业专项分析
        st.markdown("### 5. 大数据管理专业专项分析")
        
        if '大数据管理' in df['专业'].values:
            target_major = '大数据管理'
        else:
            available_majors = df['专业'].unique()
            target_major = available_majors[0]
            st.info(f"数据中未找到'大数据管理'专业，以'{target_major}'专业为例进行分析")
        
        major_df = df[df['专业'] == target_major]
        
        # 关键指标
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div style="background-color: #2e2e2e; padding: 20px; border-radius: 10px; text-align: center; color: white;">
                <h3 style="color: #4CAF50; margin: 0; font-size: 2rem;">{major_df['上课出勤率'].mean():.1%}</h3>
                <p style="margin: 5px 0; color: #ccc;">平均出勤率</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="background-color: #2e2e2e; padding: 20px; border-radius: 10px; text-align: center; color: white;">
                <h3 style="color: #4CAF50; margin: 0; font-size: 2rem;">{major_df['期末考试分数'].mean():.1f}分</h3>
                <p style="margin: 5px 0; color: #ccc;">平均期末成绩</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            pass_rate = len(major_df[major_df['期末考试分数'] >= 60]) / len(major_df)
            st.markdown(f"""
            <div style="background-color: #2e2e2e; padding: 20px; border-radius: 10px; text-align: center; color: white;">
                <h3 style="color: #4CAF50; margin: 0; font-size: 2rem;">{pass_rate:.1%}</h3>
                <p style="margin: 5px 0; color: #ccc;">及格率</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div style="background-color: #2e2e2e; padding: 20px; border-radius: 10px; text-align: center; color: white;">
                <h3 style="color: #4CAF50; margin: 0; font-size: 2rem;">{major_df['每周学习时长（小时）'].mean():.1f}小时/周</h3>
                <p style="margin: 5px 0; color: #ccc;">平均学习时长</p>
            </div>
            """, unsafe_allow_html=True)
        
        # 图表展示
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            fig_hist = px.histogram(major_df, x='上课出勤率', nbins=20,
                                   title=f'{target_major}专业出勤率分布',
                                   color_discrete_sequence=['#4CAF50'])
            fig_hist.update_layout(height=250, showlegend=False)
            st.plotly_chart(fig_hist, width='stretch')
        
        with chart_col2:
            fig_box = px.box(major_df, y='期末考试分数', x='性别',
                           title=f'{target_major}专业期末成绩分布',
                           color='性别',
                           color_discrete_map={'男': '#4CAF50', '女': '#81C784'})
            fig_box.update_layout(height=250, showlegend=False)
            st.plotly_chart(fig_box, width='stretch')

    elif page == "成绩预测":
        st.markdown('<h2 class="section-header">🔮 期末成绩预测</h2>', unsafe_allow_html=True)
        
        # 输入区域
        st.markdown("""
        <div style="background-color: #2c3e50; padding: 20px; border-radius: 10px; margin-bottom: 20px;">
            <h3 style="color: #ecf0f1; margin-bottom: 15px;">📝 输入学生信息进行成绩预测</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # 基本信息
        st.markdown("#### 基本信息")
        student_id = st.text_input("学号", value="2023000001")
        gender = st.selectbox("性别", ["男", "女"])
        major = st.selectbox("专业", df['专业'].unique())
        
        # 学习数据
        st.markdown("#### 学习数据")
        col1, col2 = st.columns(2)
        
        with col1:
            study_hours = st.slider("每周学习时长（小时）", 5, 40, 20)
            attendance = st.slider("上课出勤率", 0.5, 1.0, 0.85, 0.01)
        
        with col2:
            midterm_score = st.slider("期中考试分数", 0, 100, 80)
            homework_rate = st.slider("作业完成率", 0.5, 1.0, 0.85, 0.01)
        
        predict_button = st.button("开始预测成绩", type="primary", use_container_width=True)
        
        if predict_button:
            with st.spinner('正在预测中...'):
                rf_model, rf_r2 = train_prediction_model()
                
                if rf_model is not None:
                    input_data = np.array([[study_hours, attendance, midterm_score, homework_rate]])
                    rf_pred = rf_model.predict(input_data)[0]
            
            # 结果展示
            st.markdown("---")
            result_col1, result_col2 = st.columns([1, 2])
            
            with result_col1:
                # 学生信息
                st.markdown(f"""
                <div style="background-color: #2c3e50; padding: 20px; border-radius: 10px; color: white;">
                    <h4 style="color: #3498db;">学生信息</h4>
                    <p><strong>学号：</strong> {student_id}</p>
                    <p><strong>性别：</strong> {gender}</p>
                    <p><strong>专业：</strong> {major}</p>
                    <p><strong>学习时长：</strong> {study_hours} 小时/周</p>
                    <p><strong>出勤率：</strong> {attendance:.1%}</p>
                    <p><strong>期中成绩：</strong> {midterm_score} 分</p>
                    <p><strong>作业完成率：</strong> {homework_rate:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with result_col2:
                # 预测结果
                if rf_pred >= 60:
                    st.markdown(f"""
                    <div style="background-color: #27ae60; padding: 20px; border-radius: 10px; text-align: center; color: white;">
                        <h2 style="margin: 0; font-size: 2.5rem;">✅ 预测成绩: {rf_pred:.1f}分</h2>
                        <h3 style="margin: 10px 0;">🎉 考试通过！</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    try:
                        st.image("考试通过.jpg", width=500)
                    except:
                        st.markdown("""
                        <div style="background-color: #2ecc71; padding: 30px; border-radius: 15px; text-align: center; color: white;">
                            <h1 style="font-size: 3rem; margin: 0;">🎊 Congratulations! 🎊</h1>
                            <h2 style="margin: 10px 0;">恭喜通过考试！</h2>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background-color: #e74c3c; padding: 20px; border-radius: 10px; text-align: center; color: white;">
                        <h2 style="margin: 0; font-size: 2.5rem;">❌ 预测成绩: {rf_pred:.1f}分</h2>
                        <h3 style="margin: 10px 0;">⚠️ 考试不合格</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    try:
                        st.image("不合格.jpg", width=500)
                    except:
                        st.markdown("""
                        <div style="background-color: #c0392b; padding: 30px; border-radius: 15px; text-align: center; color: white;">
                            <h1 style="font-size: 3rem; margin: 0;">⚠️ 需要努力 ⚠️</h1>
                            <h2 style="margin: 10px 0;">考试不合格</h2>
                        </div>
                        """, unsafe_allow_html=True)
            
            # 建议区域
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div style="background-color: #34495e; padding: 15px; border-radius: 10px; color: white;">
                    <h4 style="color: #3498db;">📈 模型性能</h4>
                    <p><strong>预测准确度 (R²):</strong> {rf_r2:.3f}</p>
                    <p><strong>预测模型:</strong> 随机森林</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                suggestions = [
                    "增加每周学习时间", "提高课堂出勤率", "加强期中考试复习", "按时完成作业"
                ] if rf_pred < 60 else [
                    "保持良好学习习惯", "继续保持高出勤率", "帮助其他同学学习", "准备期末考试冲刺"
                ]
                
                st.markdown("""
                <div style="background-color: #34495e; padding: 15px; border-radius: 10px; color: white;">
                    <h4 style="color: #3498db;">💡 学习建议</h4>
                """, unsafe_allow_html=True)
                
                for suggestion in suggestions:
                    st.markdown(f"<p>• {suggestion}</p>", unsafe_allow_html=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
        
        else:
            # 未预测时的提示
            st.markdown("""
            <div style="background-color: #34495e; padding: 30px; border-radius: 15px; text-align: center; color: white; margin-top: 30px;">
                <h3>👆 请填写完整的学生信息，然后点击"开始预测成绩"按钮</h3>
                <p>系统将基于机器学习模型为您预测期末考试成绩</p>
            </div>
            """, unsafe_allow_html=True)
            
            # 统计信息
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("历史平均分", f"{df['期末考试分数'].mean():.1f}分")
            with col2:
                pass_rate = len(df[df['期末考试分数'] >= 60]) / len(df) * 100
                st.metric("历史及格率", f"{pass_rate:.1f}%")
            with col3:
                st.metric("数据样本量", f"{len(df):,}人")

else:
    st.error("无法加载数据，请检查数据文件是否存在")
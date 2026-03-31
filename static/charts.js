/**
 * Interactive Chart.js Visualizations
 * Reads data from window.__CHART_DATA__ (set by the Jinja2 template)
 */
(function () {
    'use strict';

    var chartData = window.__CHART_DATA__;
    if (!chartData) return;

    // Global Chart.js defaults for dark theme
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.borderColor = 'rgba(255,255,255,0.06)';
    Chart.defaults.font.family = "'Inter', sans-serif";
    Chart.defaults.font.size = 12;
    Chart.defaults.plugins.legend.labels.padding = 16;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(10, 14, 26, 0.95)';
    Chart.defaults.plugins.tooltip.borderColor = 'rgba(59,130,246,0.3)';
    Chart.defaults.plugins.tooltip.borderWidth = 1;
    Chart.defaults.plugins.tooltip.padding = 12;
    Chart.defaults.plugins.tooltip.cornerRadius = 10;
    Chart.defaults.plugins.tooltip.titleFont = { weight: '600', size: 13 };
    Chart.defaults.animation.duration = 1200;
    Chart.defaults.animation.easing = 'easeOutQuart';

    var sentimentColors = {
        bg: ['rgba(16,185,129,0.85)', 'rgba(245,158,11,0.85)', 'rgba(239,68,68,0.85)'],
        border: ['#10b981', '#f59e0b', '#ef4444'],
        hover: ['rgba(16,185,129,1)', 'rgba(245,158,11,1)', 'rgba(239,68,68,1)']
    };

    // ── 1. Sentiment Distribution (Doughnut) ──
    new Chart(document.getElementById('sentimentChart'), {
        type: 'doughnut',
        data: {
            labels: chartData.sentiment.labels,
            datasets: [{
                data: chartData.sentiment.values,
                backgroundColor: sentimentColors.bg,
                borderColor: sentimentColors.border,
                borderWidth: 2,
                hoverBackgroundColor: sentimentColors.hover,
                hoverBorderWidth: 3,
                hoverOffset: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '65%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { padding: 20, font: { size: 12, weight: '500' } }
                },
                tooltip: {
                    callbacks: {
                        label: function (ctx) {
                            var total = ctx.dataset.data.reduce(function (a, b) { return a + b; }, 0);
                            var pct = ((ctx.raw / total) * 100).toFixed(1);
                            return ' ' + ctx.label + ': ' + ctx.raw + ' (' + pct + '%)';
                        }
                    }
                }
            }
        }
    });

    // ── 2. Rating Distribution (Bar) ──
    new Chart(document.getElementById('ratingsChart'), {
        type: 'bar',
        data: {
            labels: chartData.ratings.labels,
            datasets: [{
                label: 'Reviews',
                data: chartData.ratings.values,
                backgroundColor: [
                    'rgba(239,68,68,0.7)',
                    'rgba(249,115,22,0.7)',
                    'rgba(245,158,11,0.7)',
                    'rgba(6,182,212,0.7)',
                    'rgba(16,185,129,0.7)'
                ],
                borderColor: [
                    '#ef4444', '#f97316', '#f59e0b', '#06b6d4', '#10b981'
                ],
                borderWidth: 2,
                borderRadius: 8,
                borderSkipped: false,
                hoverBorderWidth: 3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        title: function (items) { return 'Rating: ' + items[0].label; },
                        label: function (ctx) { return ' ' + ctx.raw + ' reviews'; }
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    ticks: { stepSize: 5, font: { size: 11 } }
                },
                x: {
                    grid: { display: false },
                    ticks: { font: { size: 12, weight: '500' } }
                }
            }
        }
    });

    // ── 3. Course Sentiment Breakdown (Stacked Bar) ──
    new Chart(document.getElementById('courseChart'), {
        type: 'bar',
        data: {
            labels: chartData.course.labels,
            datasets: [
                {
                    label: 'Positive',
                    data: chartData.course.positive,
                    backgroundColor: 'rgba(16,185,129,0.75)',
                    borderColor: '#10b981',
                    borderWidth: 1,
                    borderRadius: 4
                },
                {
                    label: 'Neutral',
                    data: chartData.course.neutral,
                    backgroundColor: 'rgba(245,158,11,0.75)',
                    borderColor: '#f59e0b',
                    borderWidth: 1,
                    borderRadius: 4
                },
                {
                    label: 'Negative',
                    data: chartData.course.negative,
                    backgroundColor: 'rgba(239,68,68,0.75)',
                    borderColor: '#ef4444',
                    borderWidth: 1,
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { padding: 16, font: { size: 11 } } }
            },
            scales: {
                x: {
                    stacked: true,
                    grid: { display: false },
                    ticks: { font: { size: 10 } }
                },
                y: {
                    stacked: true,
                    beginAtZero: true,
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    ticks: { stepSize: 5, font: { size: 11 } }
                }
            }
        }
    });

    // ── 4. Model Comparison (Grouped Bar) ──
    new Chart(document.getElementById('modelChart'), {
        type: 'bar',
        data: {
            labels: chartData.models.labels,
            datasets: [
                {
                    label: 'Accuracy',
                    data: chartData.models.accuracy,
                    backgroundColor: 'rgba(59,130,246,0.7)',
                    borderColor: '#3b82f6',
                    borderWidth: 1,
                    borderRadius: 4
                },
                {
                    label: 'F1-Score',
                    data: chartData.models.f1,
                    backgroundColor: 'rgba(139,92,246,0.7)',
                    borderColor: '#8b5cf6',
                    borderWidth: 1,
                    borderRadius: 4
                },
                {
                    label: 'CV Mean',
                    data: chartData.models.cv_mean,
                    backgroundColor: 'rgba(6,182,212,0.7)',
                    borderColor: '#06b6d4',
                    borderWidth: 1,
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { padding: 14, font: { size: 11 } } },
                tooltip: {
                    callbacks: {
                        label: function (ctx) { return ' ' + ctx.dataset.label + ': ' + ctx.raw + '%'; }
                    }
                }
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { font: { size: 9 }, maxRotation: 45 }
                },
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    ticks: {
                        callback: function (v) { return v + '%'; },
                        font: { size: 11 }
                    }
                }
            }
        }
    });

    // ── 5. Lexicon Score Analysis (Scatter) ──
    var lexiconData = chartData.lexicon;
    var scatterConfigs = [
        { label: 'Positive', color: '#10b981', filter: 'Positive' },
        { label: 'Neutral', color: '#f59e0b', filter: 'Neutral' },
        { label: 'Negative', color: '#ef4444', filter: 'Negative' }
    ];
    var scatterDatasets = scatterConfigs.map(function (s) {
        return {
            label: s.label,
            data: lexiconData.textblob
                .map(function (tb, i) {
                    return lexiconData.sentiments[i] === s.filter ? { x: tb, y: lexiconData.vader[i] } : null;
                })
                .filter(Boolean),
            backgroundColor: s.color + 'aa',
            borderColor: s.color,
            borderWidth: 1,
            pointRadius: 6,
            pointHoverRadius: 9,
            pointStyle: 'circle'
        };
    });

    new Chart(document.getElementById('lexiconChart'), {
        type: 'scatter',
        data: { datasets: scatterDatasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { padding: 14, font: { size: 11 } } },
                tooltip: {
                    callbacks: {
                        label: function (ctx) { return ' TextBlob: ' + ctx.raw.x + ' | VADER: ' + ctx.raw.y; }
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'TextBlob Polarity', color: '#94a3b8', font: { size: 11 } },
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    min: -1, max: 1,
                    ticks: { font: { size: 10 } }
                },
                y: {
                    title: { display: true, text: 'VADER Compound', color: '#94a3b8', font: { size: 11 } },
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    min: -1, max: 1,
                    ticks: { font: { size: 10 } }
                }
            }
        }
    });

    // ── 6. Feedback Length Distribution (Bar) ──
    if (chartData.lengths.labels.length > 0) {
        new Chart(document.getElementById('lengthChart'), {
            type: 'bar',
            data: {
                labels: chartData.lengths.labels,
                datasets: [{
                    label: 'Count',
                    data: chartData.lengths.values,
                    backgroundColor: 'rgba(139,92,246,0.6)',
                    borderColor: '#8b5cf6',
                    borderWidth: 2,
                    borderRadius: 6,
                    borderSkipped: false,
                    hoverBackgroundColor: 'rgba(139,92,246,0.85)'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            title: function (items) { return 'Word count: ' + items[0].label; },
                            label: function (ctx) { return ' ' + ctx.raw + ' reviews'; }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        title: { display: true, text: 'Word Count Range', color: '#94a3b8', font: { size: 11 } },
                        ticks: { font: { size: 10 }, maxRotation: 45 }
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255,255,255,0.04)' },
                        title: { display: true, text: 'Frequency', color: '#94a3b8', font: { size: 11 } },
                        ticks: { font: { size: 11 } }
                    }
                }
            }
        });
    }

    // ── 7. Course Average Ratings (Horizontal Bar) ──
    var crGradientColors = ['#3b82f6', '#8b5cf6', '#06b6d4', '#10b981', '#ec4899', '#f59e0b'];
    new Chart(document.getElementById('courseRatingsChart'), {
        type: 'bar',
        data: {
            labels: chartData.courseRatings.labels,
            datasets: [{
                label: 'Avg Rating',
                data: chartData.courseRatings.values,
                backgroundColor: chartData.courseRatings.labels.map(function (_, i) {
                    return crGradientColors[i % crGradientColors.length] + 'bb';
                }),
                borderColor: chartData.courseRatings.labels.map(function (_, i) {
                    return crGradientColors[i % crGradientColors.length];
                }),
                borderWidth: 2,
                borderRadius: 8,
                borderSkipped: false
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function (ctx) {
                            var reviews = chartData.courseRatings.reviews[ctx.dataIndex];
                            return ' Avg Rating: ' + ctx.raw + '/5.0 (' + reviews + ' reviews)';
                        }
                    }
                }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    max: 5,
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    ticks: { font: { size: 11 }, stepSize: 1 },
                    title: { display: true, text: 'Average Rating', color: '#94a3b8', font: { size: 11 } }
                },
                y: {
                    grid: { display: false },
                    ticks: { font: { size: 12, weight: '500' } }
                }
            }
        }
    });
})();

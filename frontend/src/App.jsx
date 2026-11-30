import React, { useState, useEffect } from 'react';
import axios from 'axios';
import {
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  AreaChart, Area, ComposedChart, Line, Bar, Legend
} from 'recharts';
import { Train, Clock } from 'lucide-react';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

function App() {
  const [trainsMeta, setTrainsMeta] = useState([]);
  const [trainStats, setTrainStats] = useState({});
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);

  const [selectedTrain, setSelectedTrain] = useState('');
  const [selectedStation, setSelectedStation] = useState('');
  const [stationIndex, setStationIndex] = useState(0);
  const [scheduledHour, setScheduledHour] = useState(0);
  const [dayOfWeek, setDayOfWeek] = useState(0);
  const [isHoliday, setIsHoliday] = useState(0);

  const [useLiveMode, setUseLiveMode] = useState(false);
  const [upstreamDelay, setUpstreamDelay] = useState(30);

  const [prediction, setPrediction] = useState(null);
  const [routeForecast, setRouteForecast] = useState(null);
  const [predLoading, setPredLoading] = useState(false);

  const stationsList = Object.keys(trainStats);

  useEffect(() => {
    initializeApp();
  }, []);

  useEffect(() => {
    if (selectedTrain) {
      fetchTrainStats(selectedTrain);
    }
  }, [selectedTrain]);

  useEffect(() => {
    if (!loading && selectedTrain && selectedStation) {
      fetchPrediction();
    }
  }, [selectedTrain, selectedStation, stationIndex, scheduledHour, dayOfWeek, isHoliday, useLiveMode, upstreamDelay, loading]);

  useEffect(() => {
    if (!loading && selectedTrain) {
      fetchRoutePrediction();
    }
  }, [selectedTrain, dayOfWeek, isHoliday, useLiveMode, upstreamDelay, loading]);

  const initializeApp = async () => {
    try {
      const [trainsRes, metricsRes] = await Promise.all([
        axios.get(`${API_URL}/trains`),
        axios.get(`${API_URL}/metrics`).catch(() => ({ data: null })),
      ]);
      const trains = trainsRes.data || [];
      setTrainsMeta(trains);
      setMetrics(metricsRes.data);

      if (trains.length > 0) {
        const defaultTrainObj = trains.find(t => t.train_name.startsWith('12129')) || trains[0];
        setSelectedTrain(defaultTrainObj.train_name);
        await fetchTrainStats(defaultTrainObj.train_name);
      }
      setLoading(false);
    } catch (err) {
      console.error('Error initializing app. Ensure backend is running.', err);
      setLoading(false);
    }
  };

  const fetchTrainStats = async (trainName) => {
    try {
      const res = await axios.get(`${API_URL}/stats/${encodeURIComponent(trainName)}`);
      const data = res.data || {};
      setTrainStats(data);
      const codes = Object.keys(data);
      if (codes.length > 0) {
        // Default to an intermediate or terminus station that exists on this train
        const defaultCode = codes.includes(selectedStation) ? selectedStation : codes[codes.length - 1];
        setSelectedStation(defaultCode);
        setStationIndex(data[defaultCode]?.station_index ?? 0);
        setScheduledHour(data[defaultCode]?.scheduled_hour ?? 0);
      }
    } catch (err) {
      console.error('Error fetching train stats:', err);
    }
  };

  const fetchPrediction = async () => {
    setPredLoading(true);
    try {
      const payload = {
        train_name: selectedTrain,
        station: selectedStation,
        station_index: stationIndex,
        scheduled_hour: parseInt(scheduledHour, 10) || 0,
        day_of_week: parseInt(dayOfWeek, 10),
        is_holiday: parseInt(isHoliday, 10),
        prev_delay_mins: useLiveMode ? parseFloat(upstreamDelay) || 0 : null,
      };
      const res = await axios.post(`${API_URL}/predict`, payload);
      setPrediction(res.data);
    } catch (err) {
      console.error('Prediction error', err);
    }
    setPredLoading(false);
  };

  const fetchRoutePrediction = async () => {
    try {
      const payload = {
        train_name: selectedTrain,
        day_of_week: parseInt(dayOfWeek, 10),
        is_holiday: parseInt(isHoliday, 10),
        initial_delay_mins: useLiveMode ? parseFloat(upstreamDelay) || 0 : null,
      };
      const res = await axios.post(`${API_URL}/route-predict`, payload);
      setRouteForecast(res.data);
    } catch (err) {
      console.error('Route prediction error', err);
    }
  };

  const handleTrainChange = (e) => {
    setSelectedTrain(e.target.value);
  };

  const handleStationChange = (e) => {
    const code = e.target.value;
    setSelectedStation(code);
    setStationIndex(trainStats[code]?.station_index ?? stationsList.indexOf(code));
    setScheduledHour(trainStats[code]?.scheduled_hour ?? 0);
  };

  if (loading) {
    return (
      <div className="app-container glass-panel" style={{ height: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <div className="spinner"></div>
        <p style={{ marginTop: '1rem', color: 'var(--text-secondary)' }}>Loading AI Models & Real NTES Data...</p>
      </div>
    );
  }

  const sData = trainStats[selectedStation] || {};
  const selectedTrainMeta = trainsMeta.find(t => t.train_name === selectedTrain);

  const generateChartData = (type) => {
    const data = [];
    const fit = type === 'arrival' ? sData.arrival_fit : sData.departure_fit;
    const meanVal = Math.max(5, (type === 'arrival' ? sData.mean_arr_delay : sData.mean_dep_delay) || 15);
    const maxTime = Math.max(60, Math.ceil((meanVal * 2.5) / 10) * 10);
    const step = Math.max(2, Math.round(maxTime / 30));

    for (let x = 1; x <= maxTime; x += step) {
      let density = 0;
      if (fit && fit.shape && fit.scale) {
        const k = fit.shape;
        const lam = Math.max(0.5, fit.scale);
        if (type === 'arrival') {
          density = (k / lam) * Math.pow(x / lam, k - 1) * Math.exp(-Math.pow(x / lam, k));
        } else {
          const lnTerm = Math.log(x / lam);
          density = (1 / (x * k * Math.sqrt(2 * Math.PI))) * Math.exp(-(lnTerm * lnTerm) / (2 * k * k));
        }
      } else {
        density = (x / meanVal) * Math.exp(-Math.pow(x / meanVal, 2)) * 0.05;
      }
      data.push({ time: x, probability: parseFloat((Math.max(0, density) * 100).toFixed(2)) });
    }
    return data;
  };

  const arrChartData = generateChartData('arrival');
  const depChartData = generateChartData('departure');
  const routeStops = routeForecast?.stops || [];

  const formatDelayClass = (val) => {
    if (val === null || val === undefined) return '';
    return val > 30 ? 'stat-danger' : val > 10 ? 'stat-warning' : 'stat-success';
  };

  return (
    <div className="app-container">
      <header className="header">
        <div className="header-title">
          <Train style={{ display: 'inline', marginRight: '10px', verticalAlign: 'middle', color: 'var(--accent-primary)' }} />
          <span>Indian Railways Delay & Scheduling Engine</span>
        </div>
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
          NTES Real Historical Data ({metrics?.date_range?.start || 'Oct 2026'} to {metrics?.date_range?.end || 'Oct 2026'} • {trainsMeta.length} Trains)
        </div>
      </header>

      <main className="main-content">
        <aside className="sidebar glass-panel" style={{ padding: '1.5rem' }}>
          <h2 style={{ fontSize: '1.15rem', marginBottom: '0.25rem' }}>Simulation Parameters</h2>
          {selectedTrainMeta && (
            <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
              {selectedTrainMeta.origin} → {selectedTrainMeta.terminus} ({selectedTrainMeta.station_count} stops)
            </div>
          )}

          <div className="control-group">
            <label className="control-label">Prediction Mode</label>
            <div className="mode-toggle">
              <button
                type="button"
                className={`mode-btn ${!useLiveMode ? 'active' : ''}`}
                onClick={() => setUseLiveMode(false)}
              >
                Pre-Journey
              </button>
              <button
                type="button"
                className={`mode-btn ${useLiveMode ? 'active' : ''}`}
                onClick={() => setUseLiveMode(true)}
              >
                Live Propagation
              </button>
            </div>
          </div>

          {useLiveMode && (
            <div className="control-group">
              <label className="control-label">Upstream / Origin Delay (mins)</label>
              <input
                type="number"
                className="select-input"
                value={upstreamDelay}
                onChange={e => setUpstreamDelay(e.target.value)}
              />
            </div>
          )}

          <div className="control-group">
            <label className="control-label">Select Train</label>
            <select className="select-input" value={selectedTrain} onChange={handleTrainChange}>
              {trainsMeta.map(t => (
                <option key={t.train_name} value={t.train_name}>{t.train_name}</option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label className="control-label">Target Station</label>
            <select className="select-input" value={selectedStation} onChange={handleStationChange}>
              {stationsList.map(code => {
                const st = trainStats[code];
                const tag = st?.is_origin ? ' [Origin]' : st?.is_terminus ? ' [Terminus]' : '';
                return (
                  <option key={code} value={code}>
                    {st?.station_name || code} ({code}){tag}
                  </option>
                );
              })}
            </select>
          </div>

          <div className="control-group">
            <label className="control-label">Day of Week</label>
            <select className="select-input" value={dayOfWeek} onChange={e => setDayOfWeek(e.target.value)}>
              <option value={0}>Monday</option>
              <option value={1}>Tuesday</option>
              <option value={2}>Wednesday</option>
              <option value={3}>Thursday</option>
              <option value={4}>Friday</option>
              <option value={5}>Saturday</option>
              <option value={6}>Sunday</option>
            </select>
          </div>

          <div className="control-group">
            <label className="control-label">Scheduled Hour (IST)</label>
            <input
              type="number"
              min={0}
              max={23}
              className="select-input"
              value={scheduledHour}
              onChange={e => setScheduledHour(e.target.value)}
            />
          </div>

          <div className="control-group">
            <label className="control-label">Holiday Status</label>
            <select className="select-input" value={isHoliday} onChange={e => setIsHoliday(e.target.value)}>
              <option value={0}>Regular Day</option>
              <option value={1}>National Holiday</option>
            </select>
          </div>

          <button className="btn-primary" style={{ marginTop: '0.5rem' }} onClick={() => { fetchPrediction(); fetchRoutePrediction(); }}>
            <Clock size={18} /> Recalculate Forecast
          </button>

          {metrics && (
            <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', borderTop: '1px solid var(--border-color)', paddingTop: '0.75rem', lineHeight: 1.5 }}>
              <strong>Chronological Validation:</strong><br />
              Context R²: {metrics.context_models?.arrival?.r2} (MAE {metrics.context_models?.arrival?.mae_mins}m)<br />
              Live Prop R²: {metrics.live_propagation_models?.arrival?.r2} (MAE {metrics.live_propagation_models?.arrival?.mae_mins}m)
            </div>
          )}
        </aside>

        <section className="dashboard-area">
          <div className="stats-grid">
            <div className="stat-card glass-panel">
              <div className="stat-label">Predicted Arrival Delay</div>
              {predLoading ? <div className="stat-value">...</div> : prediction?.is_origin ? (
                <div className="stat-value" style={{ color: 'var(--text-secondary)', fontSize: '1.35rem' }}>Origin (N/A)</div>
              ) : (
                <div className={`stat-value ${formatDelayClass(prediction?.predicted_arrival_delay_mins)}`}>
                  {prediction?.predicted_arrival_delay_mins >= 0 ? '+' : ''}{prediction?.predicted_arrival_delay_mins ?? 0} <span style={{ fontSize: '1rem' }}>mins</span>
                </div>
              )}
              <div className="stat-sub">
                {useLiveMode ? 'Live Propagation RF' : 'Context-Only RF'} • Mean: {sData.mean_arr_delay ?? 0}m (P85: {sData.p85_arr_delay ?? 0}m)
              </div>
            </div>

            <div className="stat-card glass-panel">
              <div className="stat-label">Predicted Departure Delay</div>
              {predLoading ? <div className="stat-value">...</div> : prediction?.is_terminus ? (
                <div className="stat-value" style={{ color: 'var(--text-secondary)', fontSize: '1.35rem' }}>Terminus (N/A)</div>
              ) : (
                <div className={`stat-value ${formatDelayClass(prediction?.predicted_departure_delay_mins)}`}>
                  {prediction?.predicted_departure_delay_mins >= 0 ? '+' : ''}{prediction?.predicted_departure_delay_mins ?? 0} <span style={{ fontSize: '1rem' }}>mins</span>
                </div>
              )}
              <div className="stat-sub">
                {useLiveMode ? 'Live Propagation RF' : 'Context-Only RF'} • Mean: {sData.mean_dep_delay ?? 0}m (P85: {sData.p85_dep_delay ?? 0}m)
              </div>
            </div>

            <div className="stat-card glass-panel">
              <div className="stat-label">Recommended Stop Buffer</div>
              <div className="stat-value" style={{ color: 'var(--accent-primary)' }}>
                +{sData.recommended_buffer_mins ?? 0} <span style={{ fontSize: '1rem' }}>mins</span>
              </div>
              <div className="stat-sub">
                Route Total Buffer: +{routeForecast?.summary?.total_recommended_buffer_mins ?? 0}m (P85 - P50 slack)
              </div>
            </div>

            <div className="stat-card glass-panel">
              <div className="stat-label">Empirical Distribution Fit</div>
              <div className="stat-value" style={{ fontSize: '1.25rem', color: 'var(--accent-secondary)' }}>
                {sData.arrival_fit?.error ? 'Insufficient Data' : `Weibull k=${sData.arrival_fit?.shape}`}
              </div>
              <div className="stat-sub">
                {sData.sample_count ?? 0} historical runs • {sData.scheduled_arrival || sData.scheduled_departure || '--:--'} IST
              </div>
            </div>
          </div>

          {/* Full-Route Delay Propagation & Scheduling Buffer Chart */}
          <div className="full-width-card glass-panel">
            <div className="chart-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span>Full-Route Delay Propagation & Recommended Schedule Buffers</span>
              <span className="badge badge-blue">{useLiveMode ? `Seeded with ${upstreamDelay}m origin delay` : 'Pre-Journey Baseline'}</span>
            </div>
            <div className="chart-wrapper">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={routeStops} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="station" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} />
                  <YAxis stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} unit="m" />
                  <Tooltip contentStyle={{ backgroundColor: '#ffffff', borderColor: '#e2e8f0', borderRadius: '4px' }} />
                  <Legend />
                  <Bar dataKey="recommended_buffer_mins" name="Rec. Buffer (mins)" fill="#93c5fd" />
                  <Line type="monotone" dataKey="predicted_arrival_delay_mins" name="Predicted Arr Delay" stroke="#2563eb" strokeWidth={2.5} dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="p85_arr_delay" name="Historical P85 Delay" stroke="#d97706" strokeDasharray="4 4" strokeWidth={2} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="charts-container">
            <div className="chart-card glass-panel">
              <div className="chart-header">
                <span>Arrival Delay Distribution (Weibull PDF)</span>
              </div>
              <div className="chart-wrapper">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={arrChartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                    <defs>
                      <linearGradient id="colorArr" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.8} />
                        <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="time" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} />
                    <YAxis stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#ffffff', borderColor: '#e2e8f0', borderRadius: '4px' }} />
                    <Area type="monotone" dataKey="probability" stroke="#3b82f6" fillOpacity={1} fill="url(#colorArr)" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="chart-card glass-panel">
              <div className="chart-header">
                <span>Departure Delay Distribution (Lognormal PDF)</span>
              </div>
              <div className="chart-wrapper">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={depChartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                    <defs>
                      <linearGradient id="colorDep" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.8} />
                        <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="time" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} />
                    <YAxis stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#ffffff', borderColor: '#e2e8f0', borderRadius: '4px' }} />
                    <Area type="monotone" dataKey="probability" stroke="#8b5cf6" fillOpacity={1} fill="url(#colorDep)" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Route Timetable & Buffer Table */}
          <div className="full-width-card glass-panel">
            <div className="chart-header">
              <span>Station-by-Station Schedule & Delay Forecast (Click a row to inspect)</span>
            </div>
            <div className="route-table-wrapper">
              <table className="route-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Station</th>
                    <th>Sched. Arr / Dep</th>
                    <th>Pred. Arr</th>
                    <th>Pred. Dep</th>
                    <th>Hist. Mean / P85</th>
                    <th>Rec. Buffer</th>
                  </tr>
                </thead>
                <tbody>
                  {routeStops.map((stop) => (
                    <tr
                      key={stop.station}
                      className={stop.station === selectedStation ? 'selected-row' : ''}
                      style={{ cursor: 'pointer' }}
                      onClick={() => {
                        setSelectedStation(stop.station);
                        setStationIndex(stop.station_index);
                        setScheduledHour(trainStats[stop.station]?.scheduled_hour ?? 0);
                      }}
                    >
                      <td>{stop.station_index + 1}</td>
                      <td>
                        <strong>{stop.station_name}</strong> <span className="badge">{stop.station}</span>
                        {stop.is_origin && <span className="badge badge-blue" style={{ marginLeft: '4px' }}>Origin</span>}
                        {stop.is_terminus && <span className="badge badge-blue" style={{ marginLeft: '4px' }}>Terminus</span>}
                      </td>
                      <td>{stop.scheduled_arrival || '--:--'} / {stop.scheduled_departure || '--:--'}</td>
                      <td>{stop.predicted_arrival_delay_mins === null ? 'N/A' : `${stop.predicted_arrival_delay_mins}m`}</td>
                      <td>{stop.predicted_departure_delay_mins === null ? 'N/A' : `${stop.predicted_departure_delay_mins}m`}</td>
                      <td>{stop.mean_arr_delay}m / {stop.p85_arr_delay}m</td>
                      <td>+{stop.recommended_buffer_mins}m</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;

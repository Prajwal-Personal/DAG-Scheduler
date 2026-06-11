import axios from "axios";

const API_BASE = "http://localhost:8000/api";

const api = {
  getDag: (pipeline = "ml_pipeline") =>
    axios
      .get(`${API_BASE}/dag`, { params: { pipeline } })
      .then((res) => res.data),
  getStatus: () => axios.get(`${API_BASE}/status`).then((res) => res.data),
  run: (config) =>
    axios.post(`${API_BASE}/run`, config).then((res) => res.data),
  reset: () => axios.post(`${API_BASE}/reset`).then((res) => res.data),
};

export default api;

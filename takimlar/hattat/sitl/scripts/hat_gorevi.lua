-- Hattat SITL gösterimi: açılışta hat boyunca bir görev yazar (ek araç gerekmez).
-- Görev: VTOL kalkış (30 m) -> direkler (sitl/hat.txt, eve göre kuzey/doğu metre) -> VTOL iniş noktasına dönüş.
-- hat.txt yoksa kuzeye düz bir hat kullanılır (16 nokta, 150 m aralık).
-- Hat takibinde (src/hat_takip.py) AUTO yalnız kalkışı yapar; yönetimi yapay zekâ GUIDED'da devralır.
-- Görev haritada (Mission Planner) hattın kendisi olarak görünür.

local YUKSEKLIK = 30
local yazildi = false

local function hat_oku()
  local noktalar = {}
  local f = io.open("hat.txt", "r")
  if f then
    for satir in f:lines() do
      local k, d = string.match(satir, "^%s*([%-%d%.]+)%s+([%-%d%.]+)")
      if k and d then
        noktalar[#noktalar + 1] = {tonumber(k), tonumber(d)}
      end
    end
    f:close()
  end
  if #noktalar < 2 then
    noktalar = {}
    for i = 1, 16 do noktalar[i] = {i * 150, 0} end
  end
  return noktalar
end

local function nokta(lat, lng, alt, cmd)
  local m = mavlink_mission_item_int_t()
  m:command(cmd)
  m:frame(3) -- MAV_FRAME_GLOBAL_RELATIVE_ALT
  m:x(lat)
  m:y(lng)
  m:z(alt)
  return m
end

local function gorev_yaz()
  local ev = ahrs:get_home()
  if not ev then return false end
  local hat = hat_oku()
  mission:clear()
  mission:set_item(0, nokta(ev:lat(), ev:lng(), 0, 16))            -- 0: ev
  mission:set_item(1, nokta(ev:lat(), ev:lng(), YUKSEKLIK, 84))   -- NAV_VTOL_TAKEOFF
  for i, kd in ipairs(hat) do
    local p = ev:copy()
    p:offset(kd[1], kd[2])                                          -- kuzey, doğu (metre)
    mission:set_item(1 + i, nokta(p:lat(), p:lng(), YUKSEKLIK, 16)) -- NAV_WAYPOINT (direk)
  end
  mission:set_item(2 + #hat, nokta(ev:lat(), ev:lng(), YUKSEKLIK, 85)) -- NAV_VTOL_LAND
  gcs:send_text(6, string.format("hattat: hat gorevi yazildi (%d direk)", #hat))
  return true
end

function update()
  if not yazildi and ahrs:home_is_set() then
    yazildi = gorev_yaz()
  end
  return update, 1000
end

return update, 3000

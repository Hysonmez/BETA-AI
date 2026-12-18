-- Hattat SITL gösterimi: açılışta hat boyunca düz bir görev yazar (ek araç gerekmez).
-- Görev: VTOL kalkış (30 m) -> hat boyunca kuzeye 16 nokta (her 150 m, 2,4 km) -> VTOL iniş noktasına dönüş.
-- Karar katmanı (src/karar.py) izolatörleri görünce GUIDED'a alıp aracı asılı tutar, sonra AUTO'ya döndürür.
-- Hat uzun tutuldu: incelemeler hat boyunca olsun, iniş yaklaşmasına denk gelmesin (~3 dk gidiş).

local YUKSEKLIK = 30
local ARALIK_M = 150
local NOKTA = 16
local yazildi = false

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
  mission:clear()
  mission:set_item(0, nokta(ev:lat(), ev:lng(), 0, 16))            -- 0: ev
  mission:set_item(1, nokta(ev:lat(), ev:lng(), YUKSEKLIK, 84))   -- NAV_VTOL_TAKEOFF
  for i = 1, NOKTA do
    local p = ev:copy()
    p:offset(i * ARALIK_M, 0)                                       -- kuzeye (hat yönü)
    mission:set_item(1 + i, nokta(p:lat(), p:lng(), YUKSEKLIK, 16)) -- NAV_WAYPOINT
  end
  mission:set_item(2 + NOKTA, nokta(ev:lat(), ev:lng(), YUKSEKLIK, 85)) -- NAV_VTOL_LAND
  gcs:send_text(6, string.format("hattat: hat gorevi yazildi (%d nokta)", mission:num_commands()))
  return true
end

function update()
  if not yazildi and ahrs:home_is_set() then
    yazildi = gorev_yaz()
  end
  return update, 1000
end

return update, 3000

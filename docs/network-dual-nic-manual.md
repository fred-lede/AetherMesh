# 雙網卡聚合 / 備援操作手冊

> 適用：NucBox-K9（Linux）、UM890（Windows 10）、DS423P（NAS），經由二層網管交換機 `192.168.1.199`。
> 目的：未來更換 AetherMesh 主機時，快速重建相同的雙卡設定。
> 最後驗證：2026-12-31（K9 802.3ad 聚合、UM890 腳本 failover、NAS LACP 皆實測通過）。

## 1. 網路拓撲總覽

| 設備 | IP | 角色 | 雙卡方式 |
|---|---|---|---|
| ZyXEL 閘道 | `192.168.1.1` | WAN 閘道 / DHCP | — |
| 二層網管交換機 | `192.168.1.199` | 8 埠 2.5G，LACP Trunk | 匯聚中樞 |
| NucBox-K9（AetherMesh 主機） | `192.168.1.210`（主）+ `192.168.1.50`（輔） | 跑 8001/8002/9001 等服務 | **802.3ad LACP 聚合**（Linux bond） |
| UM890 | `192.168.1.201`（主） | Ollama / Strata 宿主 | **主備 failover**（PowerShell 腳本，Win10 無 Teaming） |
| DS423P NAS | `192.168.1.162` | NAS | **802.3ad LACP 聚合**（DSM Link Aggregation，Trunk2 埠 5-6） |
| Mac Mini | `192.168.1.100` | 開發機 | 單卡 |

關鍵事實：

- 交換機 `.199` 只有 **HTTP Basic auth**（`http://192.168.1.199`），無 HTTPS / SSH / SNMP。
- K9 兩條線插在交換機 **埠 3、4**（Trunk1）；DS423P 兩條線插在 **埠 5、6**（Trunk2）。
- `.119` 屬於二級網管那台 hub，**不要**指派給任何主機。
- 單一連線速度上限永遠是 **2.5 Gbps**（一條物理線）；聚合的好處是多連線流量可疊加、以及單線故障自動接手。

## 2. 交換機（192.168.1.199）設定

### 2.1 K9 的 Trunk1（已建立，埠 3-4）

- Trunk 名稱：`Trunk1`
- 埠：3、4
- 模式：**LACP-Active**（不要選 Static；Static 不跑 LACP 協商，bond 永遠聚合不起來）
- K9 端必須對應 `lacp_active=1`（見 §3.2）。

### 2.2 在交換機 UI 建立 / 重建 Trunk

1. 開 `http://192.168.1.199`，Basic auth 登入。
2. 進入 Trunk 頁籤。
3. 勾選該主機的兩個埠 → 模式選 **Active**（LACP-Active）→ 按「**增加/修改**」存檔（這步不能跳過，沒存檔 K9 端會看到兩條線各自分散在不同 Aggregator）。
4. 等 60 秒，K9 端用 `cat /proc/net/bonding/bond0` 驗證：兩 slave 的 `Aggregator ID` 相同。

### 2.3 NAS 的 Trunk2（埠 5-6）

- Trunk 名稱：`Trunk2`，埠：5、6，模式：**LACP-Active**（使用者 2026-12-31 確認）。
- DS423P 的兩條線插在埠 5、6，DSM 端模式對應「平衡 TCP」（見 §5）。

## 3. K9（Linux，NetworkManager bond 802.3ad）

### 3.1 硬體識別

| 介面 | MAC | 交換機埠 |
|---|---|---|
| `enp172s0` | `84:47:09:3b:b9:54` | 3 |
| `enp171s0` | `84:47:09:3b:b9:56` | 4 |

> 換機後介面名 / MAC 會變：先用 `ip -br link` + `ethtool -P <if>`（或 `nmcli dev show <if> | grep HWADDR`）確認，再把下文的介面名與 MAC 換掉。

### 3.2 目前設定（已驗證）

- 連線 `bond0`（UUID `51000568-804c-4aeb-85c9-1bc147448b4c`）
  - `bond.options = mode=802.3ad,lacp_active=1,miimon=100,xmit_hash_policy=layer3+4`
  - IPv4 靜態：`192.168.1.210/24` + `192.168.1.50/24`，gateway `192.168.1.1`，DNS `114.114.114.114`
  - IPv6：靠 RA 自動取得（不要手動設）
- Slave 連線 `bond0-enp172s0`、`bond0-enp171s0`：各綁對應 MAC，`master=bond0`
- 舊連線「Wired connection 1」與 `netplan-enp172s0`：保留但 `connection.autoconnect no`（否則會搶走實體卡脫離 bond）

> 注意：NM 1.46 **不認 `lacp_bonding`**（舊名），要用 **`lacp_active=1`**。`fail_over_mac` 也不要設，核心預設即可。

### 3.3 從零重建（換機時用）

```bash
# 1. 先停用舊的單卡連線（名稱以 nmcli connection show 為準）
sudo nmcli connection down "Wired connection 1"
sudo nmcli connection down netplan-enp172s0

# 2. 建立 bond0（先把 enp172s0 加入，bond MAC 會自動取它的 MAC）
sudo nmcli connection add type bond ifname bond0 con-name bond0 \
  bond.options 'mode=802.3ad,lacp_active=1,miimon=100,xmit_hash_policy=layer3+4' \
  ipv4.addresses 192.168.1.210/24,192.168.1.50/24 \
  ipv4.gateway 192.168.1.1 ipv4.dns 114.114.114.114 ipv4.method manual \
  connection.autoconnect yes

# 3. 建立兩個 slave（MAC 換成新機的）
sudo nmcli connection add type ethernet ifname enp172s0 con-name bond0-enp172s0 \
  connection.master bond0 connection.slave-type bond \
  802-3-ethernet.mac-address 84:47:09:3b:b9:54 connection.autoconnect yes
sudo nmcli connection add type ethernet ifname enp171s0 con-name bond0-enp171s0 \
  connection.master bond0 connection.slave-type bond \
  802-3-ethernet.mac-address 84:47:09:3b:b9:56 connection.autoconnect yes

# 4. 啟用
sudo nmcli connection up bond0
sudo nmcli connection up bond0-enp172s0
sudo nmcli connection up bond0-enp171s0
sleep 10
cat /proc/net/bonding/bond0
ip -br addr show bond0
```

### 3.4 驗證

- `/proc/net/bonding/bond0`：`Bonding Mode: IEEE 802.3ad`、`LACP active: on`、兩 slave 的 `Aggregator ID` **相同**、`MII Status: up`。
- `ping -c3 192.168.1.210` 0% 丟包；`curl http://127.0.0.1:8001/health` → 200。
- **拔線測試**：拔一條線，bond 應靠另一條繼續（ping 零丟包）；插回後 15 秒內重新聚合（Aggregator ID 再次相同）。

### 3.5 故障排除

| 症狀 | 原因 / 解法 |
|---|---|
| 兩 slave Aggregator ID 不同 | 交換機 Trunk 未存檔，或模式選了 Static。回 UI 重存 Trunk（Active），等 60 秒。 |
| 一條 slave 脫離 bond（無 SLAVE 標記） | 舊連線搶回實體卡。`sudo nmcli connection down "<舊連線名>"` 再 `sudo nmcli connection up bond0-enpXXXX`。 |
| `lacp_bonding not among [...]` | NM 1.46 已改名 → 用 `lacp_active=1`。 |
| bond 拿到 DHCP 的 `.119` | 靜態 IP 未套用成功。確認 `ipv4.method manual` 且兩個地址都在 `bond0` 連線上；`.119` 應釋放給 hub。 |
| 頻寬只有 2.5G | 正常：單一連線上限就是一條線。多連線才會疊加。 |

### 3.6 回滾到 active-backup（交換機不支援 LACP 時）

```bash
sudo nmcli connection modify bond0 bond.options 'mode=active-backup,miimon=100,primary=enp172s0'
sudo nmcli connection down bond0; sudo nmcli connection up bond0
```

active-backup 只有 failover、無頻寬疊加，但已驗證可用。

## 4. UM890（Windows 10，Realtek 2.5G）

### 4.1 為什麼不能聚合

- Realtek 驅動**沒有 teaming 支援**（只有 Intel 有），Windows 10 也沒有 NIC Teaming 功能。
- 因此只能做**主備 failover**：canonical IP `.201` 掛在主卡，備援卡停用待命；主卡掛了由腳本把 `.201` 搬到備援卡。

### 4.2 目前設定（已驗證）

| 介面 | ifIndex | MAC | IP | 狀態 |
|---|---|---|---|---|
| 主卡（名稱「乙太網路」） | 17 | `58-47-CA-78-44-3D` | `192.168.1.201` + 閘道 `192.168.1.1`（metric 10） | Up |
| 備援卡（名稱「乙太網路 2」） | 18 | `58-47-CA-78-44-3C` | `192.168.1.200` | Disabled 待命 |

- Failover 腳本：`C:\Scripts\NicFailover.ps1`（以 **ifIndex 為準**，不碰中文介面名）
- 排程任務：`NicFailover`，每 1 分鐘執行，SYSTEM 帳號、最高權限
- Log：`C:\Scripts\nic-failover.log`；60 秒 cooldown；**單向切換**（不自動切回）

### 4.3 腳本行為

1. 每分鐘 ping 閘道 `192.168.1.1` 3 次。
2. 通 → 只寫 log，不動作。
3. 不通 → 啟用備援卡 → **先停主卡**（釋放 `.201`）→ 把 `.201` + 閘道 + metric 10 + DNS 搬到備援卡。失敗時自動復原主卡。

> 換機後 ifIndex / MAC 會變：用 `Get-NetAdapter` 查新機的兩個介面，改腳本裡的 `$PrimaryIndex` / `$BackupIndex`（其餘參數不變）。

### 4.4 安裝 / 重裝

```powershell
# 1. 腳本存成 C:\Scripts\NicFailover.ps1（內容見備份檔 /tmp/opencode/NicFailover.ps1，
#    換機時只改 PrimaryIndex / BackupIndex 兩個數字；用 here-string 寫入避免中文編碼問題）

# 2. 註冊排程任務（順序：先定義變數，再 Register）
$action   = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument '-NoProfile -ExecutionPolicy Bypass -File "C:\Scripts\NicFailover.ps1"'
$trigger  = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'NicFailover' -Action $action -Trigger $trigger -Settings $settings -RunLevel Highest -User 'SYSTEM' -Force

# 3. 手動驗證（閘道通暢應只寫 Checking log）
powershell -ExecutionPolicy Bypass -File C:\Scripts\NicFailover.ps1
Get-Content C:\Scripts\nic-failover.log -Tail 5
```

### 4.5 切回主卡（手動）

PowerShell 5.1 的 `Enable/Disable-NetAdapter` **沒有 `-InterfaceIndex`**，必須先查名稱：

```powershell
$n17 = (Get-NetAdapter -InterfaceIndex 17).Name
$n18 = (Get-NetAdapter -InterfaceIndex 18).Name

Disable-NetAdapter -Name $n18 -Confirm:$false
Enable-NetAdapter -Name $n17 -Confirm:$false
Start-Sleep 3
New-NetIPAddress -InterfaceAlias $n17 -IPAddress 192.168.1.201 -PrefixLength 24 -DefaultGateway 192.168.1.1
Set-NetIPInterface -InterfaceAlias $n17 -AddressFamily IPv4 -InterfaceMetric 10
Set-DnsClientServerAddress -InterfaceAlias $n17 -ServerAddresses @('192.168.1.1')
```

### 4.6 故障排除

| 症狀 | 原因 / 解法 |
|---|---|
| log 出現亂碼介面名找不到 | 腳本含中文且以 UTF-8 無 BOM 存檔，PS 5.1 用 Big5 解。用 ifIndex 版腳本（現行版已是）。 |
| `找不到符合參數名稱 'InterfaceIndex' 的參數` | PS 5.1 的 Enable/Disable-NetAdapter 無此參數 → 先 `Get-NetAdapter -InterfaceIndex` 查名稱再用 `-Name`。 |
| `物件已經存在` | 備援卡加 `.201` 時主卡還沒停。現行腳本已改為先停主卡再搬 IP。 |
| `Set-NetIPAddress` 無 `-DefaultGateway` | PS 5.1 限制 → 先 `Remove-NetIPAddress` 再 `New-NetIPAddress`。 |

## 5. DS423P（NAS，DSM Link Aggregation）

### 5.1 目前設定

- IP：`192.168.1.162`
- DSM：**控制面板 → 網路 → 網路介面 → Link Aggregation**，模式選 **「平衡 TCP」**（IEEE 802.3ad LACP），與交換機 Trunk 模式對應。
- 交換機端：Trunk2（埠 5-6，LACP-Active），NAS 兩條線插在此兩埠。

### 5.2 驗證

- DSM Link Aggregation 頁面：兩埠皆「連線中」（非 Standby）。
- 交換機 Trunk 狀態顯示該群組 Active。
- 拔一條 NAS 線：ping `192.168.1.162` 應維持 0% 丟包；插回後自動恢復。

### 5.3 換機注意

- NAS 換機時只需在 DSM 重新建立 Link Aggregation（平衡 TCP），並確認交換機 Trunk 埠號與新線對應；DSM 模式與交換機模式必須都是 LACP（平衡 TCP 對應 LACP-Active，不要選 Static / 平衡接收 / 平衡傳送等非 LACP 模式）。

## 6. 驗證與測速

### 6.1 連線驗證

```bash
# K9（從另一台機器測）
ping -c3 192.168.1.210
curl -s http://192.168.1.210:8001/health
curl -s http://192.168.1.201:11434/api/tags        # UM890 Ollama
ping -c3 192.168.1.162                            # DS423P

# K9 bond 狀態
cat /proc/net/bonding/bond0 | grep -E 'Bonding Mode|Slave Interface|Aggregator ID|MII Status'
```

### 6.2 頻寬測速（HTTP 500MB，下載）

```bash
# 在 K9
dd if=/dev/zero of=/tmp/opencode/lan-test.bin bs=1M count=500 status=none
cd /tmp/opencode && python3 -m http.server 18080 --bind 192.168.1.210 &

# 在對端（UM890 / Mac）
curl -o /dev/null -w "time:%{time_total}s speed:%{speed_download} B/s\n" http://192.168.1.210:18080/lan-test.bin
# 預期：~290 MB/s ≈ 2.32 Gbps（單連線上限）
```

> 備註：iperf3 server 若以 root 執行，`kill` 需 `sudo`；測完記得停 server 並刪測試檔。

## 7. 更換 AetherMesh 電腦 Checklist

1. **先記錄舊機**：`ip -br link`（介面名 + MAC）、`nmcli connection show`（bond 設定）、交換機 UI 的 Trunk 埠號。
2. **交換機**：新線插回**相同的埠**（K9 埠 3-4），Trunk 不用改；若埠變了，照 §2.2 重存 Trunk。
3. **新機 Linux**：照 §3.3 建立 bond，MAC / 介面名換成新機的；IP 維持 `.210` + `.50`、閘道 `.1`；舊的單卡連線設 `autoconnect no`。
4. **驗證**：Aggregator ID 一致 → health 200 → 拔線測試。
5. **UM890**（若換）：照 §4.3 改 ifIndex，重裝腳本與排程任務；`.201` 必須維持（其他設定都指它）。
6. **NAS**（若換）：DSM Link Aggregation 選平衡 TCP，新線插回 Trunk2 埠 5-6。
7. **AetherMesh 服務**：服務以 launcher 管理（`runtime/launcher`），新機部署後確認 8001/8002/9001 health；`config/cluster.yaml` 的 `node-01` IP 若不變則不用改。

## 8. 相關檔案

- 本手冊：`docs/network-dual-nic-manual.md`
- K9 bond 建立腳本（舊版 active-backup，已被 802.3ad 取代）：`/tmp/opencode/bond_active_backup.sh`
- UM890 failover 腳本備份：`/tmp/opencode/NicFailover.ps1`
- 節點 IP 登記：`config/cluster.yaml`

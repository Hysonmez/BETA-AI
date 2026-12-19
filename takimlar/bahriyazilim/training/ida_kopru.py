"""Optional one-way local telemetry bridge, reading AQUA JSONL from stdin."""
import argparse
import os
import json
import sys


def payload(line):
    p=json.loads(line)
    if p.get('schema')!='aqua/1' or type(p.get('valid')) is not bool:
        raise ValueError('Geçersiz AQUA mesajı')
    # No images, commands or simulated pump outputs on the vehicle channel.
    keep=('schema','seq','stream','source','t_s','valid','limit_cm','level_cm',
          'rate_cm_s','eta_s','state','conditional','above','latched','motion')
    q={key:p.get(key) for key in keep}
    if not p['valid']:
        q.update(state='unseen',level_cm=None,eta_s=None,rate_cm_s=None,above=False)
    return json.dumps(q,allow_nan=False,separators=(',',':'))


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--out',choices=['stdout','mqtt','ros2'],default='stdout')
    dest=arg.parse_args().out
    publish=lambda s:print(s,flush=True)
    close=lambda:None
    if dest=='mqtt':
        import paho.mqtt.client as mqtt
        client=mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.connect('127.0.0.1',1883,keepalive=30)
        client.loop_start()
        def publish(s):
            token=client.publish('bahrirota/aqua/telemetry',s,qos=1,retain=False)
            token.wait_for_publish(timeout=2)
            if not token.is_published():
                raise TimeoutError('Yerel MQTT alıcısı yanıt vermedi')
        def close():
            client.disconnect()
            client.loop_stop()
    elif dest=='ros2':
        os.environ['ROS_LOCALHOST_ONLY']='1'
        os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST'
        import rclpy
        from std_msgs.msg import String
        rclpy.init(args=[])
        node=rclpy.create_node('aqua_telemetry')
        pub=node.create_publisher(String,'/bahrirota/aqua/telemetry',10)
        def publish(s):
            pub.publish(String(data=s))
            rclpy.spin_once(node,timeout_sec=0.)
        def close():
            node.destroy_node()
            rclpy.shutdown()
    try:
        for line in sys.stdin:
            if line.strip():
                publish(payload(line))
    finally:
        close()


if __name__=='__main__':
    main()
